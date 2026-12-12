export default function StatusBadge({ status, docCount }) {
  const label =
    status === 'healthy'
      ? `${docCount} chunks indexed`
      : status === 'checking'
        ? 'Connecting...'
        : 'Backend offline';

  return (
    <div className={`status-pill status-${status}`}>
      <span className="status-indicator" />
      <span>{label}</span>
    </div>
  );
}
