import { useState } from 'react';

const DEFAULTS = {
  gemini: { model: 'gemini-2.5-flash', base_url: '' },
  openai: { model: 'gpt-4o-mini', base_url: '' },
  openai_compatible: { model: '', base_url: 'https://api.openai.com/v1' },
  ollama: { model: 'qwen2.5:7b', base_url: 'http://localhost:11434' },
};

export default function ModelSettingsModal({ initialConfig, onSave, onClear, onClose }) {
  const [provider, setProvider] = useState(initialConfig?.provider || 'gemini');
  const [apiKey, setApiKey] = useState(initialConfig?.api_key || '');
  const [baseUrl, setBaseUrl] = useState(
    initialConfig?.base_url ?? DEFAULTS[initialConfig?.provider || 'gemini'].base_url
  );
  const [model, setModel] = useState(
    initialConfig?.model ?? DEFAULTS[initialConfig?.provider || 'gemini'].model
  );

  const handleProviderChange = (next) => {
    setProvider(next);
    setBaseUrl(DEFAULTS[next].base_url);
    setModel(DEFAULTS[next].model);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    onSave({
      provider,
      api_key: apiKey.trim() || undefined,
      base_url: baseUrl.trim() || undefined,
      model: model.trim() || undefined,
    });
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <span className="modal-title">Model &amp; Provider (Session Only)</span>
          <button type="button" className="docs-panel-close" onClick={onClose}>
            ×
          </button>
        </div>

        <form className="modal-form" onSubmit={handleSubmit}>
          <label className="modal-field">
            <span>Provider</span>
            <select
              className="modal-input"
              value={provider}
              onChange={(e) => handleProviderChange(e.target.value)}
            >
              <option value="gemini">Google Gemini</option>
              <option value="openai">OpenAI</option>
              <option value="openai_compatible">OpenAI-Compatible</option>
              <option value="ollama">Ollama</option>
            </select>
          </label>

          {(provider === 'ollama' || provider === 'openai_compatible') && (
            <label className="modal-field">
              <span>Base URL</span>
              <input
                type="url"
                className="modal-input"
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
                placeholder={DEFAULTS[provider].base_url}
                required
              />
            </label>
          )}

          {provider !== 'ollama' && (
            <label className="modal-field">
              <span>API Key {provider === 'openai_compatible' ? '(optional)' : ''}</span>
              <input
                type="password"
                className="modal-input"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="Stored in sessionStorage only"
                required={provider === 'gemini' || provider === 'openai'}
              />
            </label>
          )}

          <label className="modal-field">
            <span>Model</span>
            <input
              type="text"
              className="modal-input"
              value={model}
              onChange={(e) => setModel(e.target.value)}
              placeholder={DEFAULTS[provider].model || 'model-name'}
            />
          </label>

          <div className="modal-actions">
            <button type="button" className="modal-btn-ghost" onClick={onClear}>
              Use .env default
            </button>
            <button type="submit" className="composer-send">
              Save for session
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
