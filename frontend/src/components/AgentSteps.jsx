const SEARCH_PIPELINE = [
  { node: 'rewrite_query', label: 'Rewrite query' },
  { node: 'router', label: 'Route request' },
  { node: 'search_notes', label: 'Search documents' },
  { node: 'grade_retrieval', label: 'Grade relevance' },
  { node: 'generate_answer', label: 'Generate answer' },
  { node: 'hallucination_guard', label: 'Verify groundedness' },
];

const DIRECT_TOOL_LABELS = {
  calculate: 'Evaluate math',
  list_docs: 'List documents',
  direct_answer: 'Answer directly',
};

function DotGridIcon() {
  return (
    <span className="dot-grid-loader" aria-hidden="true">
      <span />
      <span />
      <span />
      <span />
    </span>
  );
}

export default function AgentSteps({ steps = [], isRunning = false }) {
  if (!steps.length && !isRunning) return null;

  const completedNodes = new Map(steps.map((s) => [s.node, s]));

  // Detect if router chose a direct tool (calculate / list_docs / direct_answer)
  const directNode = steps.find((s) => s.node in DIRECT_TOOL_LABELS);
  const routerStep = completedNodes.get('router');
  const routedTool = routerStep?.detail?.replace('tool: ', '').trim();

  let checklist = SEARCH_PIPELINE;
  if (directNode) {
    checklist = [
      { node: 'rewrite_query', label: 'Rewrite query' },
      { node: 'router', label: 'Route request' },
      { node: directNode.node, label: DIRECT_TOOL_LABELS[directNode.node] },
    ];
  } else if (routedTool && routedTool !== 'search') {
    const mappedNode = routedTool === 'direct' ? 'direct_answer' : routedTool;
    if (mappedNode in DIRECT_TOOL_LABELS) {
      checklist = [
        { node: 'rewrite_query', label: 'Rewrite query' },
        { node: 'router', label: 'Route request' },
        { node: mappedNode, label: DIRECT_TOOL_LABELS[mappedNode] },
      ];
    }
  } else if (completedNodes.has('fast_path') || completedNodes.has('cache')) {
    checklist = steps.map((s) => ({ node: s.node, label: s.label }));
  }

  // First uncompleted step is "in_progress" while running
  const firstPendingIdx = isRunning
    ? checklist.findIndex((item) => !completedNodes.has(item.node))
    : -1;

  const items = checklist.map((item, idx) => {
    const doneStep = completedNodes.get(item.node);
    if (doneStep) {
      return { ...item, status: 'done', detail: doneStep.detail };
    }
    if (idx === firstPendingIdx) {
      return { ...item, status: 'in_progress', detail: '' };
    }
    return { ...item, status: 'pending', detail: '' };
  });

  return (
    <details className="agent-steps">
      <summary>{isRunning ? 'Agent working...' : 'Agent activity'}</summary>
      <ul className="agent-steps-list">
        {items.map((item) => (
          <li key={item.node} className={`agent-step-item step-${item.status}`}>
            <span className="step-icon">
              {item.status === 'done' && <span className="step-check">✓</span>}
              {item.status === 'in_progress' && <DotGridIcon />}
              {item.status === 'pending' && <span className="step-circle" />}
            </span>
            <span className="step-label">{item.label}</span>
            {item.detail && <span className="step-detail">{item.detail}</span>}
          </li>
        ))}
      </ul>
    </details>
  );
}
