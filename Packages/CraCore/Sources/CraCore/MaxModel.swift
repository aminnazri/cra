import Foundation

/// Which model Max features run on. Apple Intelligence is Cra's own (on-device, Apple silicon only); the other two
/// are this fork's addition for Macs without it, such as Intel Macs: Claude through Anthropic's Messages API, or any
/// server that speaks OpenAI's chat completions (Ollama, LM Studio, llama.cpp, vLLM). Both send the prompt (tab
/// titles, page text) to that server.
public enum MaxModelProvider: String, Codable, CaseIterable, Sendable {
    case appleIntelligence
    case claude
    case openAICompatible

    public var title: String {
        switch self {
        case .appleIntelligence: return "Apple Intelligence"
        case .claude: return "Claude (Anthropic API)"
        case .openAICompatible: return "Self-hosted (OpenAI-compatible)"
        }
    }

    public var isRemote: Bool { self != .appleIntelligence }
}

/// What Settings ▸ Max keeps about the model. The API key isn't here: the app keeps it in the Keychain.
public struct MaxModelConfig: Codable, Equatable, Sendable {
    public static let defaultClaudeModel = "claude-opus-5-5"
    public static let defaultServerURL = "http://localhost:11434/v1"

    public var provider: MaxModelProvider
    public var claudeModel: String
    /// The server's OpenAI-style base URL, up to and including `/v1`.
    public var serverURL: String
    public var serverModel: String

    public init(provider: MaxModelProvider = .appleIntelligence, claudeModel: String = defaultClaudeModel,
                serverURL: String = defaultServerURL, serverModel: String = "") {
        self.provider = provider
        self.claudeModel = claudeModel
        self.serverURL = serverURL
        self.serverModel = serverModel
    }

    /// Missing keys take their defaults, so a config saved by an older build still loads.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        provider = (try? c.decode(MaxModelProvider.self, forKey: .provider)) ?? .appleIntelligence
        claudeModel = (try? c.decode(String.self, forKey: .claudeModel)) ?? Self.defaultClaudeModel
        serverURL = (try? c.decode(String.self, forKey: .serverURL)) ?? Self.defaultServerURL
        serverModel = (try? c.decode(String.self, forKey: .serverModel)) ?? ""
    }

    /// Whether a remote provider has what a request needs. Claude needs a key; a local server usually doesn't.
    public func remoteReady(hasAPIKey: Bool) -> Bool {
        switch provider {
        case .appleIntelligence: return false
        case .claude: return hasAPIKey && !Self.trimmed(claudeModel).isEmpty
        case .openAICompatible: return MaxModelHTTP.endpoint(serverURL, path: "chat/completions") != nil && !Self.trimmed(serverModel).isEmpty
        }
    }

    /// The line under Settings ▸ Max's card while a remote provider is in use.
    public var explanation: String {
        switch provider {
        case .appleIntelligence: return ""
        case .claude: return "Max features run on Claude (\(Self.trimmed(claudeModel))). What they read (tab titles, page text) is sent to Anthropic."
        case .openAICompatible:
            let host = URL(string: Self.trimmed(serverURL))?.host() ?? "your server"
            return "Max features run on \(Self.trimmed(serverModel).isEmpty ? "a model" : Self.trimmed(serverModel)) at \(host). What they read (tab titles, page text) is sent there."
        }
    }

    static func trimmed(_ s: String) -> String { s.trimmingCharacters(in: .whitespacesAndNewlines) }
}

/// The HTTP side of a remote Max model, without URLSession: building the request and reading the answer, so both are
/// tested here. Every feature asks for JSON matching a schema and decodes it itself.
public enum MaxModelHTTP {
    public static let anthropicURL = URL(string: "https://api.anthropic.com/v1/messages")!
    public static let anthropicVersion = "2026-10-21"
    /// Server-side refusal fallback, on the models that take it.
    public static let fallbackBeta = "server-side-fallback-2026-07-01"
    static let fallbackModels: Set<String> = ["claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"]
    /// Thinking can't be turned off on current Claude models, and it counts against `max_tokens`: leave room.
    public static let claudeMaxTokens = 16000
    public static let timeout: TimeInterval = 120

    /// How an OpenAI-compatible server is asked for JSON. Strict `jsonSchema` first; servers whose model takes only
    /// `json_object` (DeepSeek's API, many LiteLLM backends) get the schema in the instructions instead.
    public enum JSONMode: Sendable { case jsonSchema, jsonObject }

    public enum Failure: Error, Equatable {
        case notConfigured
        case http(status: Int, message: String)
        case refused
        case truncated
        case noAnswer
    }

    /// `base` + `path`, for an http(s) base URL; nil for anything else.
    public static func endpoint(_ base: String, path: String) -> URL? {
        var trimmed = MaxModelConfig.trimmed(base)
        while trimmed.hasSuffix("/") { trimmed.removeLast() }
        guard let url = URL(string: trimmed + "/" + path), let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https", url.host() != nil else { return nil }
        return url
    }

    /// One request asking for JSON that matches `schema` (a JSON Schema object whose objects all set
    /// `additionalProperties: false`, as both APIs require for strict output).
    public static func request(config: MaxModelConfig, apiKey: String?, instructions: String, prompt: String,
                               schemaName: String, schema: [String: Any], responseTokens: Int,
                               mode: JSONMode = .jsonSchema) throws -> URLRequest {
        let key = apiKey.map(MaxModelConfig.trimmed) ?? ""
        switch config.provider {
        case .appleIntelligence:
            throw Failure.notConfigured
        case .claude:
            let model = MaxModelConfig.trimmed(config.claudeModel)
            guard !key.isEmpty, !model.isEmpty else { throw Failure.notConfigured }
            var body: [String: Any] = [
                "model": model,
                "max_tokens": max(claudeMaxTokens, responseTokens),
                "system": instructions,
                "messages": [["role": "user", "content": prompt]],
            ]
            var output: [String: Any] = ["format": ["type": "json_schema", "schema": schema]]
            // These are short sorting and naming jobs: low effort keeps them quick and cheap. Effort isn't
            // accepted by the older Haiku models.
            if !model.hasPrefix("claude-haiku-4") && !model.hasPrefix("claude-3") { output["effort"] = "low" }
            body["output_config"] = output
            var request = URLRequest(url: anthropicURL, timeoutInterval: timeout)
            if fallbackModels.contains(model) {
                body["fallbacks"] = "default"
                request.setValue(fallbackBeta, forHTTPHeaderField: "anthropic-beta")
            }
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "content-type")
            request.setValue(key, forHTTPHeaderField: "x-api-key")
            request.setValue(anthropicVersion, forHTTPHeaderField: "anthropic-version")
            request.httpBody = try JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])
            return request
        case .openAICompatible:
            let model = MaxModelConfig.trimmed(config.serverModel)
            guard !model.isEmpty, let url = endpoint(config.serverURL, path: "chat/completions") else { throw Failure.notConfigured }
            var system = instructions
            let format: [String: Any]
            switch mode {
            case .jsonSchema:
                format = ["type": "json_schema", "json_schema": ["name": schemaName, "strict": true, "schema": schema]]
            case .jsonObject:
                // json_object mode wants the word JSON in the prompt, and gets the shape only from the text.
                let shape = (try? JSONSerialization.data(withJSONObject: schema, options: [.sortedKeys]))
                    .map { String(decoding: $0, as: UTF8.self) } ?? "{}"
                system += "\n\nAnswer with only a JSON object, no other text, matching this JSON Schema:\n" + shape
                format = ["type": "json_object"]
            }
            let body: [String: Any] = [
                "model": model,
                "messages": [["role": "system", "content": system], ["role": "user", "content": prompt]],
                "response_format": format,
                "temperature": 0,
                // Reasoning models spend tokens thinking before they answer.
                "max_tokens": max(8192, responseTokens * 4),
                "stream": false,
            ]
            var request = URLRequest(url: url, timeoutInterval: timeout)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "content-type")
            if !key.isEmpty { request.setValue("Bearer \(key)", forHTTPHeaderField: "authorization") }
            request.httpBody = try JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])
            return request
        }
    }

    /// Whether a failed strict-schema request is worth one retry in `json_object` mode: the server turned the request
    /// down (400/422) or answered with text that isn't JSON.
    public static func shouldRetryAsJSONObject(_ error: Error) -> Bool {
        switch error {
        case Failure.http(let status, _): return status == 400 || status == 422
        case Failure.noAnswer: return true
        default: return false
        }
    }

    /// The JSON the model answered with, from the raw HTTP response.
    public static func answer(provider: MaxModelProvider, status: Int, data: Data) throws -> Data {
        let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        guard (200..<300).contains(status) else {
            let error = object?["error"] as? [String: Any]
            let message = (error?["message"] as? String) ?? (object?["error"] as? String)
                ?? String(decoding: data.prefix(300), as: UTF8.self)
            throw Failure.http(status: status, message: message)
        }
        guard let object else { throw Failure.noAnswer }
        let text: String
        switch provider {
        case .appleIntelligence:
            throw Failure.notConfigured
        case .claude:
            switch object["stop_reason"] as? String {
            case "refusal": throw Failure.refused
            case "max_tokens": throw Failure.truncated
            default: break
            }
            let blocks = object["content"] as? [[String: Any]] ?? []
            text = blocks.filter { $0["type"] as? String == "text" }.compactMap { $0["text"] as? String }.joined()
        case .openAICompatible:
            let choice = (object["choices"] as? [[String: Any]])?.first
            if choice?["finish_reason"] as? String == "length" { throw Failure.truncated }
            text = ((choice?["message"] as? [String: Any])?["content"] as? String) ?? ""
        }
        let json = stripFence(text)
        guard !json.isEmpty else { throw Failure.noAnswer }
        return Data(json.utf8)
    }

    /// Small local models sometimes wrap JSON in a Markdown fence even when asked for a schema, and reasoning models
    /// (DeepSeek, Qwen) can put their `<think>` block before it.
    static func stripFence(_ text: String) -> String {
        var s = MaxModelConfig.trimmed(text)
        if s.hasPrefix("<think>") {
            guard let end = s.range(of: "</think>") else { return "" }
            s = MaxModelConfig.trimmed(String(s[end.upperBound...]))
        }
        guard s.hasPrefix("```") else { return s }
        if let newline = s.firstIndex(of: "\n") { s = String(s[s.index(after: newline)...]) } else { return "" }
        if s.hasSuffix("```") { s.removeLast(3) }
        return MaxModelConfig.trimmed(s)
    }
}

extension TidyTabs {
    /// Tidy Tabs' answer schema for a remote model: the same shape as the on-device `TidyAnswer`.
    public static var answerSchema: [String: Any] {
        [
            "type": "object",
            "properties": [
                "assignments": [
                    "type": "array",
                    "description": "One assignment for every tab, in the tabs' order",
                    "items": [
                        "type": "object",
                        "properties": [
                            "tab": ["type": "integer", "description": "The tab's id"],
                            "group": ["type": "string", "description": "The name of the tab's group: the topic, trip, task or project it shares with other tabs, in one to three words"],
                        ],
                        "required": ["tab", "group"],
                        "additionalProperties": false,
                    ],
                ],
            ],
            "required": ["assignments"],
            "additionalProperties": false,
        ]
    }

    private struct RemoteAnswer: Decodable {
        struct Assignment: Decodable { let tab: Int; let group: String }
        let assignments: [Assignment]
    }

    /// Proposals from a remote model's JSON answer.
    public static func proposals(fromJSON data: Data) throws -> [Proposal] {
        let answer = try JSONDecoder().decode(RemoteAnswer.self, from: data)
        return proposals(answer.assignments.map { (tab: $0.tab, group: $0.group) })
    }
}
