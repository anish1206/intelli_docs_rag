import StatusBadge from './StatusBadge';

export default function Header({
  status,
  docCount,
  onToggleSidebar,
  onToggleDocsPanel,
  onOpenSettings,
  activeProvider,
  sessionDocCount = 0,
}) {
  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="icon-btn"
          onClick={onToggleSidebar}
          aria-label="Toggle sessions"
        >
          ☰
        </button>
        <span className="brand-name">IntelliDocs</span>
        <span className="brand-tag">Agentic RAG</span>
      </div>
      <div className="topbar-right">
        <StatusBadge status={status} docCount={docCount} />
        <button
          type="button"
          className="docs-toggle-btn"
          onClick={onOpenSettings}
          aria-label="Model settings"
        >
          {activeProvider ? `Model: ${activeProvider}` : 'Model: .env'}
        </button>
        <button
          type="button"
          className="docs-toggle-btn"
          onClick={onToggleDocsPanel}
          aria-label="Toggle documents panel"
        >
          Docs ({sessionDocCount})
        </button>
      </div>
    </header>
  );
}
