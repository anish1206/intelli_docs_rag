import AgentSteps from './AgentSteps';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import SourceCard from './SourceCard';

export default function ChatMessage({ message }) {
  const isUser = message.role === 'user';

  if (isUser) {
    return (
      <div className="msg-row msg-user">
        <div className="msg-user-bubble">
          <div className="msg-text">{message.content}</div>
        </div>
      </div>
    );
  }

  return (
    <div className="msg-row msg-assistant">
      <div className="msg-role">Agent</div>
      <div className="msg-body">
        {(message.steps?.length > 0 || message.isStreaming) && (
          <AgentSteps steps={message.steps || []} isRunning={Boolean(message.isStreaming)} />
        )}
        {message.content && (
          <div className="msg-text msg-markdown">
            <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
              {message.content}
            </ReactMarkdown>
          </div>
        )}
        {message.sources?.length > 0 && (
          <details className="msg-sources">
            <summary>Sources ({message.sources.length})</summary>
            <div className="msg-source-list">
              {message.sources.map((src, i) => (
                <SourceCard key={i} source={src} />
              ))}
            </div>
          </details>
        )}
      </div>
    </div>
  );
}
