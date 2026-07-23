"""Streamlit chat interface for persistent, grounded GeoGATE AI conversations."""

import streamlit as st

from app.frontend.chat_runtime import build_chat_service, build_tutor_service
from app.memory.models import ConversationMessage, MessageRole
from app.core.config import get_settings
from app.core.startup import StartupReport, validate_startup
from app.rag.providers.factory import build_llm_client
from app.rag.factory import RAGComponents
from app.services.indexer import IndexerService
from app.document_loader.service import DocumentIngestionService


@st.cache_resource
def _get_rag_components():
    """Create one set of RAG components for the Streamlit session."""
    settings = get_settings()
    return RAGComponents(settings)

@st.cache_resource
def _get_chat_service():
    """Create one session-local service while keeping all messages durable in SQLite."""
    settings = get_settings()
    llm = build_llm_client(settings)
    return build_chat_service(llm, settings, _get_rag_components())

@st.cache_resource
def _get_tutor_service():
    """Create session-local tutor service."""
    settings = get_settings()
    llm = build_llm_client(settings)
    return build_tutor_service(llm, settings, _get_rag_components())

@st.cache_resource
def _get_startup_report() -> StartupReport | None:
    """Run the shared startup checks once for the Streamlit process."""
    settings = get_settings()
    if not settings.startup_validation_enabled:
        return None
    return validate_startup(settings)


def _render_sources(message: ConversationMessage) -> None:
    """Render persisted source provenance below a grounded assistant response."""
    if message.confidence_score is not None:
        st.caption(f"Confidence: {message.confidence_score:.0%}")
    if not message.sources:
        return
    with st.expander("Retrieved sources", expanded=False):
        for source in message.sources:
            st.markdown(
                f"**{source.book_name}** — Page {source.page_number} — "
                f"Chapter: {source.chapter}  \n"
                f"Source confidence: {source.confidence_score:.0%}"
            )


def _render_visuals(message: ConversationMessage) -> None:
    """Render educational diagrams and extracted figures."""
    if message.diagrams:
        for diagram_path in message.diagrams:
            try:
                st.image(diagram_path, caption="Educational Diagram", use_column_width=True)
            except Exception:
                pass
                
    if message.figures:
        with st.expander("Extracted Document Figures", expanded=False):
            cols = st.columns(2)
            for i, figure_path in enumerate(message.figures):
                try:
                    cols[i % 2].image(figure_path, caption=f"Figure {i+1}", use_column_width=True)
                except Exception:
                    pass

def _render_message(message: ConversationMessage) -> None:
    """Display one stored message using Streamlit's native markdown-capable chat bubble."""
    with st.chat_message(message.role.value):
        st.markdown(message.content)
        if message.role is MessageRole.ASSISTANT:
            _render_visuals(message)
            _render_sources(message)



def _render_chat():
    service = _get_chat_service()
    st.info(
        "Answers are restricted to indexed study materials. Each answer shows its retrieved "
        "book, page, chapter, and confidence score."
    )
    
    with st.sidebar:
        st.header("Conversations")
        if st.button("New conversation", use_container_width=True):
            st.session_state.conversation_id = "new"
            st.rerun()
        conversations = service.list_conversations()
        if conversations:
            labels = {conversation.conversation_id: conversation.title for conversation in conversations}
            labels["new"] = "+ New Conversation"
            options = ["new"] + [c.conversation_id for c in conversations]
            
            current_id = st.session_state.get("conversation_id", "new")
            selected_id = st.selectbox(
                "Recent conversations",
                options=options,
                index=options.index(current_id) if current_id in options else 0,
                format_func=labels.get,
            )
            if selected_id == "new":
                st.session_state.pop("conversation_id", None)
            else:
                st.session_state.conversation_id = selected_id
            
    conversation_id = st.session_state.get("conversation_id")
    if conversation_id:
        for message in service.get_messages(conversation_id):
            _render_message(message)
    else:
        st.markdown("Ask a question after indexing your study materials.")

    question = st.chat_input("Ask about your GATE Geology study materials")
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        streamed_text = ""
        completed_message: ConversationMessage | None = None
        for event in service.stream_chat(st.session_state.get("conversation_id"), question):
            st.session_state.conversation_id = event.conversation_id
            if event.event_type == "token":
                streamed_text += event.token
                placeholder.markdown(f"{streamed_text}▌")
            elif event.assistant_message is not None:
                completed_message = event.assistant_message
                placeholder.markdown(completed_message.content)
        if completed_message is not None:
            _render_visuals(completed_message)
            _render_sources(completed_message)


def _render_practice():
    tutor_service = _get_tutor_service()
    st.subheader("Quiz Mode")
    
    topic = st.text_input("Enter a topic for the quiz (e.g. Igneous Rocks, Volcanoes):")
    if st.button("Generate Quiz") and topic:
        with st.spinner("Generating quiz..."):
            st.session_state.current_quiz = tutor_service.generate_quiz(topic)
            st.session_state.quiz_topic = topic
            st.session_state.quiz_score = None
            
    if "current_quiz" in st.session_state and st.session_state.current_quiz:
        quiz = st.session_state.current_quiz
        with st.form("quiz_form"):
            user_answers = {}
            for i, mcq in enumerate(quiz):
                st.markdown(f"**Q{i+1}: {mcq.question}**")
                options = [opt.text for opt in mcq.options]
                user_answers[i] = st.radio(f"Select option for Q{i+1}", options, key=f"q_{i}", index=None, label_visibility="collapsed")
                st.divider()
            
            submitted = st.form_submit_button("Submit Answers")
            if submitted:
                score = 0
                for i, mcq in enumerate(quiz):
                    st.markdown(f"**Q{i+1}: {mcq.question}**")
                    selected = user_answers[i]
                    correct_opt = next((opt for opt in mcq.options if opt.is_correct), mcq.options[0])
                    
                    if selected == correct_opt.text:
                        st.success(f"✅ Correct! You chose: {selected}")
                        score += 1
                    else:
                        st.error(f"❌ Incorrect. You chose: {selected}. Correct answer: {correct_opt.text}")
                    
                    st.info(f"Explanation: {correct_opt.explanation}")
                    st.divider()
                
                st.session_state.quiz_score = score
                st.write(f"**Final Score: {score} / {len(quiz)}**")
                tutor_service.record_quiz_score(st.session_state.quiz_topic, score, len(quiz))


def _render_revision():
    tutor_service = _get_tutor_service()
    st.subheader("Revision Mode")
    
    mode = st.radio("Select Mode", ["Chapter Summary & Important Points", "Flashcards"], horizontal=True)
    topic = st.text_input("Enter topic to revise:")
    
    if st.button("Generate Material") and topic:
        with st.spinner("Generating..."):
            if mode == "Flashcards":
                flashcards = tutor_service.generate_flashcards(topic)
                for i, fc in enumerate(flashcards):
                    with st.expander(f"Flashcard {i+1}: {fc.front}", expanded=False):
                        st.markdown(fc.back)
            else:
                revision = tutor_service.generate_revision(topic)
                st.markdown("### Summary")
                st.markdown(revision.summary)
                
                st.markdown("### Important Points")
                for pt in revision.important_points:
                    st.markdown(f"- {pt}")
                    
                st.markdown("### Common GATE Questions")
                for q in revision.common_questions:
                    st.markdown(f"- {q}")


def _render_progress():
    tutor_service = _get_tutor_service()
    st.subheader("Progress Tracking")
    
    progress = tutor_service.get_progress()
    if not progress:
        st.write("No quiz results yet. Take a mock test in the Practice tab!")
        return
        
    for res in progress:
        st.write(f"**{res.topic}** — Score: {res.score}/{res.total_questions} — Date: {res.created_at.strftime('%Y-%m-%d %H:%M')}")


def render_application() -> None:
    """Render a persistent chat session with streaming output and source transparency."""
    settings = get_settings()
    st.set_page_config(page_title=settings.app_name, page_icon="🌍", layout="wide")

    startup_report = _get_startup_report()
    if startup_report is not None and not startup_report.ready:
        st.error("### ⚠️ GeoGATE AI needs configuration changes")
        st.code(startup_report.render())
        st.stop()

    st.title(f"🌍 {settings.app_name}")
    st.caption("Grounded GATE Geology study assistant & tutor")

    with st.sidebar:
        page = st.radio("Navigation", ["Chat", "Practice", "Revision", "Progress"])
        st.divider()
        
        components = RAGComponents(settings)
        doc_count = len(components.embedding_pipeline._repository.get_indexed_document_hashes())
        
        st.subheader("System Status")
        st.caption(f"**LLM:** {settings.llm_provider.upper()} ({settings.ollama_model})")
        st.caption(f"**Embedding:** {settings.embedding_model_name}")
        st.caption(f"**Indexed Documents:** {doc_count}")
        st.caption(f"**ChromaDB:** Active ({settings.chroma_collection_name})")
        
        st.divider()
        st.subheader("Actions")
        if st.button("🔄 Reindex Resources", use_container_width=True):
            with st.spinner("Reindexing..."):
                ingestion = DocumentIngestionService(repository=components.embedding_pipeline._repository, settings=settings)
                indexer = IndexerService(
                    repository=components.embedding_pipeline._repository,
                    ingestion_service=ingestion,
                    embedding_pipeline=components.embedding_pipeline,
                    settings=settings
                )
                results = indexer.run_auto_indexer()
                st.success(f"Done! Ingested: {results['ingested']}, Skipped: {results['skipped']}, Failed: {results['failed']}")
                
        if st.button("🗑️ Clear Vector Database", use_container_width=True):
            with st.spinner("Clearing..."):
                import chromadb
                client = chromadb.PersistentClient(path=str(settings.chroma_persist_directory))
                try:
                    client.delete_collection(settings.chroma_collection_name)
                    st.success("Vector database cleared. Please reindex.")
                except Exception:
                    st.warning("Collection was already empty.")
                
        if st.button("✨ Refresh Knowledge Base", use_container_width=True):
            st.rerun()

    if page == "Chat":
        _render_chat()
    elif page == "Practice":
        _render_practice()
    elif page == "Revision":
        _render_revision()
    elif page == "Progress":
        _render_progress()
