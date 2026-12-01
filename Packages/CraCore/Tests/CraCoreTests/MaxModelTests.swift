import CraCore
import Foundation
import Testing

/// Max on a remote model (this fork): Claude or an OpenAI-compatible server stands in for Apple Intelligence.
@Suite struct MaxModelTests {
    private func body(_ request: URLRequest) throws -> [String: Any] {
        let data = try #require(request.httpBody)
        return try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    @Test func readinessNeedsWhatEachProviderUses() {
        #expect(!MaxModelConfig().remoteReady(hasAPIKey: true))
        #expect(!MaxModelConfig(provider: .claude).remoteReady(hasAPIKey: false))
        #expect(MaxModelConfig(provider: .claude).remoteReady(hasAPIKey: true))
        #expect(!MaxModelConfig(provider: .claude, claudeModel: "  ").remoteReady(hasAPIKey: true))
        #expect(!MaxModelConfig(provider: .openAICompatible).remoteReady(hasAPIKey: false))
        #expect(MaxModelConfig(provider: .openAICompatible, serverModel: "llama3.2").remoteReady(hasAPIKey: false))
        #expect(!MaxModelConfig(provider: .openAICompatible, serverURL: "ftp://x/v1", serverModel: "m").remoteReady(hasAPIKey: false))
    }

    @Test func olderConfigLoadsWithDefaults() throws {
        let config = try JSONDecoder().decode(MaxModelConfig.self, from: Data(#"{"provider":"claude"}"#.utf8))
        #expect(config == MaxModelConfig(provider: .claude))
        let junk = try JSONDecoder().decode(MaxModelConfig.self, from: Data(#"{"provider":"nope"}"#.utf8))
        #expect(junk.provider == .appleIntelligence)
    }

    @Test func endpointJoinsBaseAndPath() {
        #expect(MaxModelHTTP.endpoint("http://localhost:11434/v1/", path: "chat/completions")?.absoluteString
                == "http://localhost:11434/v1/chat/completions")
        #expect(MaxModelHTTP.endpoint("localhost:11434", path: "chat/completions") == nil)
        #expect(MaxModelHTTP.endpoint("", path: "chat/completions") == nil)
    }

    @Test func claudeRequestAsksForStructuredJSON() throws {
        let request = try MaxModelHTTP.request(config: MaxModelConfig(provider: .claude), apiKey: " sk-test ",
                                               instructions: "sys", prompt: "tabs", schemaName: "tidy",
                                               schema: TidyTabs.answerSchema, responseTokens: 200)
        #expect(request.url == MaxModelHTTP.anthropicURL)
        #expect(request.value(forHTTPHeaderField: "x-api-key") == "sk-test")
        #expect(request.value(forHTTPHeaderField: "anthropic-version") == MaxModelHTTP.anthropicVersion)
        #expect(request.value(forHTTPHeaderField: "anthropic-beta") == MaxModelHTTP.fallbackBeta)
        let json = try body(request)
        #expect(json["model"] as? String == "claude-opus-5-5")
        #expect(json["system"] as? String == "sys")
        #expect(json["fallbacks"] as? String == "default")
        #expect(json["thinking"] == nil)
        let output = try #require(json["output_config"] as? [String: Any])
        #expect(output["effort"] as? String == "low")
        #expect((output["format"] as? [String: Any])?["type"] as? String == "json_schema")
    }

    @Test func claudeRequestLeavesOutWhatOlderModelsReject() throws {
        let config = MaxModelConfig(provider: .claude, claudeModel: "claude-haiku-4-5")
        let request = try MaxModelHTTP.request(config: config, apiKey: "k", instructions: "", prompt: "",
                                               schemaName: "t", schema: [:], responseTokens: 10)
        let json = try body(request)
        #expect(json["fallbacks"] == nil)
        #expect(request.value(forHTTPHeaderField: "anthropic-beta") == nil)
        #expect((json["output_config"] as? [String: Any])?["effort"] == nil)
    }

    @Test func claudeWithoutKeyIsNotConfigured() {
        #expect(throws: MaxModelHTTP.Failure.notConfigured) {
            try MaxModelHTTP.request(config: MaxModelConfig(provider: .claude), apiKey: nil, instructions: "",
                                     prompt: "", schemaName: "t", schema: [:], responseTokens: 10)
        }
    }

    @Test func serverRequestUsesChatCompletions() throws {
        let config = MaxModelConfig(provider: .openAICompatible, serverURL: "http://10.0.0.5:1234/v1", serverModel: "qwen")
        let noKey = try MaxModelHTTP.request(config: config, apiKey: "", instructions: "sys", prompt: "p",
                                             schemaName: "tidy", schema: TidyTabs.answerSchema, responseTokens: 100)
        #expect(noKey.url?.absoluteString == "http://10.0.0.5:1234/v1/chat/completions")
        #expect(noKey.value(forHTTPHeaderField: "authorization") == nil)
        let json = try body(noKey)
        let messages = try #require(json["messages"] as? [[String: Any]])
        #expect(messages.map { $0["role"] as? String } == ["system", "user"])
        let format = try #require(json["response_format"] as? [String: Any])
        #expect(format["type"] as? String == "json_schema")
        let keyed = try MaxModelHTTP.request(config: config, apiKey: "abc", instructions: "", prompt: "",
                                             schemaName: "t", schema: [:], responseTokens: 1)
        #expect(keyed.value(forHTTPHeaderField: "authorization") == "Bearer abc")
    }

    @Test func claudeAnswerReadsTextAndStops() throws {
        let ok = #"{"stop_reason":"end_turn","content":[{"type":"thinking","thinking":""},{"type":"text","text":"{\"a\":1}"}]}"#
        #expect(try MaxModelHTTP.answer(provider: .claude, status: 200, data: Data(ok.utf8)) == Data(#"{"a":1}"#.utf8))
        #expect(throws: MaxModelHTTP.Failure.refused) {
            try MaxModelHTTP.answer(provider: .claude, status: 200, data: Data(#"{"stop_reason":"refusal","content":[]}"#.utf8))
        }
        #expect(throws: MaxModelHTTP.Failure.truncated) {
            try MaxModelHTTP.answer(provider: .claude, status: 200, data: Data(#"{"stop_reason":"max_tokens","content":[]}"#.utf8))
        }
        #expect(throws: MaxModelHTTP.Failure.http(status: 401, message: "invalid x-api-key")) {
            try MaxModelHTTP.answer(provider: .claude, status: 401,
                                    data: Data(#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#.utf8))
        }
    }

    @Test func serverAnswerToleratesAFence() throws {
        let fenced = #"{"choices":[{"finish_reason":"stop","message":{"content":"```json\n{\"a\":1}\n```"}}]}"#
        #expect(try MaxModelHTTP.answer(provider: .openAICompatible, status: 200, data: Data(fenced.utf8)) == Data(#"{"a":1}"#.utf8))
        #expect(throws: MaxModelHTTP.Failure.truncated) {
            try MaxModelHTTP.answer(provider: .openAICompatible, status: 200,
                                    data: Data(#"{"choices":[{"finish_reason":"length","message":{"content":"{"}}]}"#.utf8))
        }
        #expect(throws: MaxModelHTTP.Failure.noAnswer) {
            try MaxModelHTTP.answer(provider: .openAICompatible, status: 200, data: Data(#"{"choices":[]}"#.utf8))
        }
    }

    @Test func jsonObjectModePutsTheSchemaInTheInstructions() throws {
        let config = MaxModelConfig(provider: .openAICompatible, serverURL: "https://llm.example.com/v1", serverModel: "low")
        let request = try MaxModelHTTP.request(config: config, apiKey: "k", instructions: "Group tabs.", prompt: "p",
                                               schemaName: "tidy", schema: TidyTabs.answerSchema, responseTokens: 100,
                                               mode: .jsonObject)
        let json = try body(request)
        #expect((json["response_format"] as? [String: Any])?["type"] as? String == "json_object")
        let messages = try #require(json["messages"] as? [[String: Any]])
        let system = try #require(messages.first?["content"] as? String)
        #expect(system.hasPrefix("Group tabs."))
        #expect(system.contains("JSON"))
        #expect(system.contains("\"assignments\""))
        #expect(json["model"] as? String == "low")
    }

    @Test func onlyRejectionsAndNonJSONAreRetriedAsJSONObject() {
        #expect(MaxModelHTTP.shouldRetryAsJSONObject(MaxModelHTTP.Failure.http(status: 400, message: "response_format")))
        #expect(MaxModelHTTP.shouldRetryAsJSONObject(MaxModelHTTP.Failure.noAnswer))
        #expect(!MaxModelHTTP.shouldRetryAsJSONObject(MaxModelHTTP.Failure.http(status: 401, message: "key")))
        #expect(!MaxModelHTTP.shouldRetryAsJSONObject(MaxModelHTTP.Failure.http(status: 500, message: "down")))
        #expect(!MaxModelHTTP.shouldRetryAsJSONObject(MaxModelHTTP.Failure.truncated))
    }

    @Test func reasoningBlockBeforeTheAnswerIsDropped() throws {
        let content = #"{"choices":[{"finish_reason":"stop","message":{"content":"<think>tabs 0 and 1 are Tokyo</think>\n{\"a\":1}"}}]}"#
        #expect(try MaxModelHTTP.answer(provider: .openAICompatible, status: 200, data: Data(content.utf8)) == Data(#"{"a":1}"#.utf8))
        let unfinished = #"{"choices":[{"finish_reason":"stop","message":{"content":"<think>still going"}}]}"#
        #expect(throws: MaxModelHTTP.Failure.noAnswer) {
            try MaxModelHTTP.answer(provider: .openAICompatible, status: 200, data: Data(unfinished.utf8))
        }
    }

    @Test func tidyAnswerBecomesProposals() throws {
        let json = Data(#"{"assignments":[{"tab":0,"group":"Trip"},{"tab":1,"group":"Work"}]}"#.utf8)
        let proposals = try TidyTabs.proposals(fromJSON: json)
        #expect(proposals.map(\.name) == ["Trip", "Work"])
        #expect(proposals.map(\.tabs) == [[0], [1]])
    }
}
