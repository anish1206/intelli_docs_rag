import { useState, useEffect, useRef, useCallback } from 'react';
import Header from './components/Header';
import ChatMessage from './components/ChatMessage';
import QuestionInput from './components/QuestionInput';
import ModelSettingsModal from './components/ModelSettingsModal';
import {
  checkBackendHealth,
  askQuestionStream,
  getSessions,
  getChatHistory,
  getSessionDocuments,
  uploadSessionDocument,
  deleteSession,
} from './services/api';
import './App.css';

export default function App() {
  const [healthStatus, setHealthStatus] = useState('checking');
  const [docCount, setDocCount] = useState(0);
  const [question, setQuestion] = useState('');
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState(null);

  const [sessionId, setSessionId] = useState(() => Date.now().toString());
  const [sessions, setSessions] = useState([]);
  const [sessionDocs, setSessionDocs] = useState([]);
  const [uploadingFileName, setUploadingFileName] = useState(null);
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [isDocsPanelOpen, setIsDocsPanelOpen] = useState(true);
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [llmConfig, setLlmConfig] = useState(() => {
    try {
      const saved = sessionStorage.getItem('intellidocs_llm_config');
      return saved ? JSON.parse(saved) : null;
    } catch {
      return null;
    }
  });

  const chatBottomRef = useRef(null);
  const abortControllerRef = useRef(null);

  const loadSessionHistory = useCallback(async (sid) => {
    try {
      const [history, docs] = await Promise.all([
        getChatHistory(sid),
        getSessionDocuments(sid),
      ]);
      setMessages(
        history.map((msg, idx) => ({
          id: `hist-${idx}`,
          role: msg.role,
          content: msg.content,
          sources: [],
          steps: [],
        }))
      );
      setSessionDocs(docs);
    } catch (error) {
      console.error('Error loading history:', error);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    async function init() {
      try {
        const data = await checkBackendHealth();
        if (cancelled) return;
        setHealthStatus('healthy');
        setDocCount(data.vector_store_documents ?? 0);

        const loadedSessions = await getSessions();
        if (cancelled) return;
        setSessions(loadedSessions);
        if (loadedSessions.length > 0) {
          const latestId = loadedSessions[0].id;
          setSessionId(latestId);
          loadSessionHistory(latestId);
        }
      } catch (err) {
        if (!cancelled) {
          console.warn('Backend server is offline or unreachable:', err);
          setHealthStatus('offline');
        }
      }
    }
    init();
    return () => {
      cancelled = true;
    };
  }, [loadSessionHistory]);

  useEffect(() => {
    chatBottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading, errorMsg]);

  const handleSelectSession = (sid) => {
    setSessionId(sid);
    loadSessionHistory(sid);
  };

  const handleNewSession = () => {
    const newId = Date.now().toString();
    setSessionId(newId);
    setMessages([]);
    setSessionDocs([]);
    setErrorMsg(null);
  };

  const handleDeleteSession = async (e, sid) => {
    e.stopPropagation();
    try {
      await deleteSession(sid);
      const remaining = sessions.filter((s) => s.id !== sid);
      setSessions(remaining);
      if (sid === sessionId) {
        if (remaining.length > 0) {
          setSessionId(remaining[0].id);
          loadSessionHistory(remaining[0].id);
        } else {
          handleNewSession();
        }
      }
    } catch (err) {
      setErrorMsg(err.message || 'Failed to delete session.');
    }
  };

  const handleUpload = async (file) => {
    setErrorMsg(null);
    setUploadingFileName(file.name);
    try {
      await uploadSessionDocument(sessionId, file);
      const [docs, updatedSessions] = await Promise.all([
        getSessionDocuments(sessionId),
        getSessions(),
      ]);
      setSessionDocs(docs);
      setSessions(updatedSessions);
    } catch (err) {
      setErrorMsg(err.message || 'Document upload failed.');
    } finally {
      setUploadingFileName(null);
    }
  };

  const handleSubmit = async (e) => {
    if (e) e.preventDefault();
    const queryText = question.trim();
    if (!queryText || isLoading) return;

    setErrorMsg(null);
    const userId = `u-${Date.now()}`;
    const assistantId = `a-${Date.now()}`;
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setMessages((prev) => [
      ...prev,
      { id: userId, role: 'user', content: queryText },
      { id: assistantId, role: 'assistant', content: '', steps: [], sources: [], isStreaming: true },
    ]);
    setQuestion('');
    setIsLoading(true);

    try {
      await askQuestionStream(queryText, sessionId, {
        signal: controller.signal,
        llmConfig,
        onStep: (step) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId ? { ...m, steps: [...(m.steps || []), step] } : m
            )
          );
        },
        onDone: (data) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? {
                    ...m,
                    content: data.answer || '',
                    sources: data.sources || [],
                    isStreaming: false,
                  }
                : m
            )
          );
        },
        onError: (err) => {
          setErrorMsg(err.message);
        },
      });

      const updatedSessions = await getSessions();
      setSessions(updatedSessions);
    } catch (err) {
      if (err.name === 'AbortError') {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, content: m.content || 'Stopped.', isStreaming: false }
              : m
          )
        );
      } else {
        setErrorMsg(err.message || 'Failed to get response.');
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, isStreaming: false } : m))
        );
      }
    } finally {
      abortControllerRef.current = null;
      setIsLoading(false);
    }
  };

  const handleStop = () => {
    abortControllerRef.current?.abort();
  };

  const handleSaveSettings = (cfg) => {
    setLlmConfig(cfg);
    sessionStorage.setItem('intellidocs_llm_config', JSON.stringify(cfg));
    setIsSettingsOpen(false);
  };

  const handleClearSettings = () => {
    setLlmConfig(null);
    sessionStorage.removeItem('intellidocs_llm_config');
    setIsSettingsOpen(false);
  };

  return (
    <div className="workspace">
      {isSidebarOpen && (
        <aside className="sidebar">
          <div className="sidebar-header">
            <button type="button" className="new-thread-btn" onClick={handleNewSession}>
              + New thread
            </button>
          </div>
          <div className="sidebar-list">
            {sessions.length === 0 ? (
              <div className="sidebar-empty">No threads yet</div>
            ) : (
              sessions.map((s) => (
                <div
                  key={s.id}
                  className={`session-row ${s.id === sessionId ? 'active' : ''}`}
                >
                  <button
                    type="button"
                    className="session-item"
                    onClick={() => handleSelectSession(s.id)}
                  >
                    {s.title || 'Untitled thread'}
                  </button>
                  <button
                    type="button"
                    className="session-delete"
                    onClick={(e) => handleDeleteSession(e, s.id)}
                    aria-label="Delete thread"
                    title="Delete thread"
                  >
                    ×
                  </button>
                </div>
              ))
            )}
          </div>
        </aside>
      )}

      <div className="main-pane">
        <Header
          status={healthStatus}
          docCount={docCount}
          onToggleSidebar={() => setIsSidebarOpen((v) => !v)}
          onToggleDocsPanel={() => setIsDocsPanelOpen((v) => !v)}
          onOpenSettings={() => setIsSettingsOpen(true)}
          activeProvider={llmConfig?.provider}
          sessionDocCount={sessionDocs.length}
        />

        <main className="chat-scroll">
          <div className="chat-container">
            {messages.length === 0 ? (
              <div className="empty-state">
                <h1>Ask your indexed documents</h1>
                <p>
                  Queries route through query rewriting, document search, relevance grading, and
                  groundedness verification.
                </p>
              </div>
            ) : (
              messages.map((msg) => <ChatMessage key={msg.id} message={msg} />)
            )}

            {errorMsg && <div className="error-banner">{errorMsg}</div>}
            <div ref={chatBottomRef} />
          </div>
        </main>

        <footer className="composer-bar">
          <div className="composer-wrap">
            <QuestionInput
              question={question}
              setQuestion={setQuestion}
              onSubmit={handleSubmit}
              onStop={handleStop}
              onUpload={handleUpload}
              isLoading={isLoading}
              isUploading={Boolean(uploadingFileName)}
              disabled={healthStatus === 'offline'}
            />
          </div>
        </footer>
      </div>

      {isDocsPanelOpen && (
        <aside className="docs-panel">
          <div className="docs-panel-header">
            <span className="docs-panel-title">Documents</span>
            <button
              type="button"
              className="docs-panel-close"
              onClick={() => setIsDocsPanelOpen(false)}
              aria-label="Hide documents panel"
            >
              ×
            </button>
          </div>
          <div className="docs-panel-list">
            {uploadingFileName && (
              <div className="docs-panel-item docs-uploading-card">
                <span className="dot-grid-loader upload-loader" aria-hidden="true">
                  <span />
                  <span />
                  <span />
                  <span />
                </span>
                <div className="docs-uploading-info">
                  <div className="docs-panel-name" title={uploadingFileName}>
                    {uploadingFileName}
                  </div>
                  <div className="docs-panel-meta">Indexing...</div>
                </div>
              </div>
            )}
            {sessionDocs.length === 0 && !uploadingFileName ? (
              <div className="docs-panel-empty">No documents uploaded in this thread.</div>
            ) : (
              sessionDocs.map((d) => (
                <div key={d.id} className="docs-panel-item">
                  <div className="docs-panel-name" title={d.filename}>
                    {d.filename}
                  </div>
                  <div className="docs-panel-meta">{d.chunk_count} chunks</div>
                </div>
              ))
            )}
          </div>
        </aside>
      )}
      {isSettingsOpen && (
        <ModelSettingsModal
          initialConfig={llmConfig}
          onSave={handleSaveSettings}
          onClear={handleClearSettings}
          onClose={() => setIsSettingsOpen(false)}
        />
      )}
    </div>
  );
}
