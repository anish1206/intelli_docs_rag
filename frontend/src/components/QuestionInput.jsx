import { useLayoutEffect, useRef } from 'react';

export default function QuestionInput({
  question,
  setQuestion,
  onSubmit,
  onStop,
  onUpload,
  isLoading,
  isUploading,
  disabled,
}) {
  const fileInputRef = useRef(null);
  const textareaRef = useRef(null);

  useLayoutEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;

    textarea.style.height = 'auto';
    textarea.style.height = `${textarea.scrollHeight}px`;
  }, [question]);

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (question.trim() && !isLoading && !disabled) {
        onSubmit();
      }
    }
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file && onUpload) {
      onUpload(file);
    }
    e.target.value = '';
  };

  return (
    <form className="composer" onSubmit={onSubmit}>
      <input
        ref={fileInputRef}
        type="file"
        accept=".pdf,.doc,.docx,.ppt,.pptx,.txt"
        style={{ display: 'none' }}
        onChange={handleFileChange}
      />
      <button
        type="button"
        className="composer-attach"
        onClick={() => fileInputRef.current?.click()}
        disabled={disabled || isLoading || isUploading}
        title="Upload document to this thread"
      >
        {isUploading ? '...' : '+'}
      </button>
      <textarea
        ref={textareaRef}
        className="composer-input"
        rows={1}
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={disabled ? 'Backend offline — start uvicorn on port 8000' : 'Ask your documents...'}
        disabled={disabled || isLoading}
      />
      {isLoading ? (
        <button type="button" className="composer-send composer-stop" onClick={onStop}>
          Stop
        </button>
      ) : (
        <button
          type="submit"
          className="composer-send"
          disabled={!question.trim() || disabled}
        >
          Send
        </button>
      )}
    </form>
  );
}
