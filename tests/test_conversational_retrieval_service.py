import json
import unittest

from shieldbot.conversation import (
    ChatMessage,
    ConversationalRetrievalService,
    InMemoryConversationMemory,
    QueryRewriter,
)


class FakeProvider:
    model = "fake"

    def __init__(self, rewritten):
        self.rewritten = rewritten
        self.calls = 0

    def complete_json(self, *, system_prompt, user_prompt):
        self.calls += 1
        return json.dumps({
            "standalone_query": self.rewritten,
            "is_follow_up": True,
            "needs_clarification": False,
            "clarification_question": None,
        })


class FakeRetrievalPipeline:
    def __init__(self):
        self.queries = []

    def search_detailed(self, query, *, top_k=5, candidate_k=15, rrf_k=60, batch_size=None):
        self.queries.append(query)
        return {"query": query, "reranked_results": [{"chunk_id": "test-chunk"}]}


class ConversationalRetrievalServiceTests(unittest.TestCase):
    def test_rewritten_query_is_sent_to_retrieval(self):
        memory = InMemoryConversationMemory()
        memory.add_message("s1", "user", "What is the Gold plan waiting period?")
        memory.add_message("s1", "assistant", "I found the Gold plan policy information.")
        provider = FakeProvider("What is the waiting period for Health Shield Plus Platinum?")
        pipeline = FakeRetrievalPipeline()
        service = ConversationalRetrievalService(
            memory=memory,
            query_rewriter=QueryRewriter(provider),
            retrieval_pipeline=pipeline,
        )
        result = service.prepare_question("s1", "What about Platinum?")
        self.assertEqual(
            pipeline.queries,
            ["What is the waiting period for Health Shield Plus Platinum?"],
        )
        self.assertIsNotNone(result.retrieval_response)
        self.assertEqual(result.original_question, "What about Platinum?")

    def test_retrieval_is_skipped_when_clarification_is_needed(self):
        memory = InMemoryConversationMemory()
        provider = FakeProvider("Unused")
        # No history means a contextual fragment cannot be safely resolved.
        pipeline = FakeRetrievalPipeline()
        service = ConversationalRetrievalService(
            memory=memory,
            query_rewriter=QueryRewriter(provider),
            retrieval_pipeline=pipeline,
        )
        result = service.prepare_question("s1", "What about Platinum?")
        self.assertTrue(result.needs_clarification)
        self.assertIsNone(result.retrieval_response)
        self.assertEqual(pipeline.queries, [])
        self.assertEqual(provider.calls, 0)

    def test_user_and_assistant_messages_are_recorded_in_session(self):
        memory = InMemoryConversationMemory()
        pipeline = FakeRetrievalPipeline()
        service = ConversationalRetrievalService(
            memory=memory,
            query_rewriter=QueryRewriter(FakeProvider("unused")),
            retrieval_pipeline=pipeline,
        )
        service.prepare_question("s1", "What is Health Shield Plus?", top_k=1, candidate_k=1)
        service.record_assistant_response("s1", "Here is the supported information.")
        history = memory.get_history("s1")
        self.assertEqual([m.role for m in history], ["user", "assistant"])

    def test_sessions_do_not_share_retrieval_context(self):
        memory = InMemoryConversationMemory()
        memory.add_message("s1", "user", "What is the Gold plan waiting period?")
        memory.add_message("s1", "assistant", "Gold plan information.")
        pipeline = FakeRetrievalPipeline()
        provider = FakeProvider("unused")
        service = ConversationalRetrievalService(
            memory=memory,
            query_rewriter=QueryRewriter(provider),
            retrieval_pipeline=pipeline,
        )
        result = service.prepare_question("s2", "What about Platinum?")
        self.assertTrue(result.needs_clarification)
        self.assertEqual(provider.calls, 0)
        self.assertEqual(pipeline.queries, [])

    def test_assistant_response_requires_nonempty_text(self):
        memory = InMemoryConversationMemory()
        service = ConversationalRetrievalService(
            memory=memory,
            query_rewriter=QueryRewriter(FakeProvider("unused")),
            retrieval_pipeline=FakeRetrievalPipeline(),
        )
        with self.assertRaises(ValueError):
            service.record_assistant_response("s1", " ")


if __name__ == "__main__":
    unittest.main()
