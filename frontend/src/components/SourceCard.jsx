export default function SourceCard({ source }) {
  const name = source?.filename || source?.source_file || source?.source || 'Document';
  const page = source?.page_no ? `p. ${source.page_no}` : null;

  return (
    <span className="source-chip">
      <span className="source-name">{name}</span>
      {page && <span className="source-page">{page}</span>}
    </span>
  );
}
