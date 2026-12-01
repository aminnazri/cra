import Foundation
import Observation
import Security

/// The remote model Max features use where Apple Intelligence can't run (this fork): which provider, kept in
/// UserDefaults, and its API key, kept in the Keychain. Requests and answers are built and read by `MaxModelHTTP`
/// in CraCore; this only sends them.
@MainActor @Observable
final class MaxModelClient {
    static let shared = MaxModelClient()

    private static let defaultsKey = "maxModelConfig"
    private static let keychainService = "Cra Max Model"

    var config: MaxModelConfig {
        didSet {
            guard config != oldValue else { return }
            if let data = try? JSONEncoder().encode(config) { defaults.set(data, forKey: Self.defaultsKey) }
            changed()
        }
    }
    /// Whether a key is stored for the current provider, without reading it into the view.
    private(set) var hasAPIKey = false

    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let session: URLSession
    /// Told when the provider or its key changes, so Max's features re-read their availability.
    @ObservationIgnored var onChange: () -> Void = {}

    init(defaults: UserDefaults = .standard, session: URLSession = .shared) {
        self.defaults = defaults
        self.session = session
        config = defaults.data(forKey: Self.defaultsKey).flatMap { try? JSONDecoder().decode(MaxModelConfig.self, from: $0) }
            ?? MaxModelConfig()
        hasAPIKey = !(Self.readKey(config.provider) ?? "").isEmpty
    }

    /// A remote provider is chosen and has what it needs.
    var remoteReady: Bool { config.remoteReady(hasAPIKey: hasAPIKey) }

    func setAPIKey(_ key: String) {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        Self.writeKey(trimmed.isEmpty ? nil : trimmed, provider: config.provider)
        hasAPIKey = !trimmed.isEmpty
        changed()
    }

    /// Asks the remote model for JSON matching `schema`; returns the JSON.
    func respond(instructions: String, prompt: String, schemaName: String, schema: [String: Any],
                 responseTokens: Int) async throws -> Data {
        let config = self.config
        do {
            return try await send(config, instructions: instructions, prompt: prompt, schemaName: schemaName,
                                  schema: schema, responseTokens: responseTokens, mode: .jsonSchema)
        } catch where config.provider == .openAICompatible && MaxModelHTTP.shouldRetryAsJSONObject(error) {
            // The server's model may not take a strict schema (DeepSeek, many LiteLLM backends): once more as
            // plain JSON mode, with the schema in the instructions.
            CraLog.note("Max model: retrying in JSON object mode")
            return try await send(config, instructions: instructions, prompt: prompt, schemaName: schemaName,
                                  schema: schema, responseTokens: responseTokens, mode: .jsonObject)
        }
    }

    private func send(_ config: MaxModelConfig, instructions: String, prompt: String, schemaName: String,
                      schema: [String: Any], responseTokens: Int, mode: MaxModelHTTP.JSONMode) async throws -> Data {
        let request = try MaxModelHTTP.request(config: config, apiKey: Self.readKey(config.provider),
                                               instructions: instructions, prompt: prompt, schemaName: schemaName,
                                               schema: schema, responseTokens: responseTokens, mode: mode)
        let (data, response) = try await session.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        do {
            return try MaxModelHTTP.answer(provider: config.provider, status: status, data: data)
        } catch let MaxModelHTTP.Failure.http(code, message) {
            // The log names the provider and the status, never the prompt.
            CraLog.note("Max model: \(config.provider.rawValue) answered \(code): \(message.prefix(200))")
            throw MaxModelHTTP.Failure.http(status: code, message: message)
        }
    }

    private func changed() {
        hasAPIKey = !(Self.readKey(config.provider) ?? "").isEmpty
        onChange()
    }

    // MARK: Keychain

    nonisolated private static func query(_ provider: MaxModelProvider) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: keychainService,
         kSecAttrAccount as String: provider.rawValue]
    }

    nonisolated private static func readKey(_ provider: MaxModelProvider) -> String? {
        guard provider.isRemote else { return nil }
        var q = query(provider)
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var item: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &item) == errSecSuccess, let data = item as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    private static func writeKey(_ key: String?, provider: MaxModelProvider) {
        guard provider.isRemote else { return }
        let q = query(provider)
        SecItemDelete(q as CFDictionary)
        guard let key else { return }
        var add = q
        add[kSecValueData as String] = Data(key.utf8)
        add[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlock
        SecItemAdd(add as CFDictionary, nil)
    }
}
