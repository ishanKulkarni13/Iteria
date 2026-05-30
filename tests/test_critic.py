import unittest
from unittest.mock import MagicMock, patch

from engine.config.settings import Settings
from engine.core.critic import AlwaysApproveCritic, SimpleCritic
from engine.llm.critic import GeminiCritic
from engine.models import Citation, CriticResult, DraftAnswer, RetrievedItem


class TestSimpleCritic(unittest.TestCase):
	def setUp(self) -> None:
		self.settings = Settings(
			accept_overall_threshold=0.35,
			min_groundedness=0.30,
			min_relevance=0.20,
			min_completeness=0.20,
		)

	def test_grounded_answer_approves(self) -> None:
		"""A well-cited, relevant answer should receive a high groundedness score."""
		critic = SimpleCritic(settings=self.settings)
		contexts = [
			RetrievedItem(
				chunk_id="doc1::chunk0",
				text="Iteria is an agentic Retrieval-Augmented Generation (RAG) system.",
				score=1.0,
			)
		]
		draft = DraftAnswer(
			text="Iteria is an agentic Retrieval-Augmented Generation (RAG) system.",
			citations=[Citation(
				chunk_id="doc1::chunk0",
				quote="Iteria is an agentic Retrieval-Augmented Generation (RAG) system.",
			)],
		)
		res = critic.evaluate(
			"what is the iteria core project?", draft=draft, contexts=contexts
		)
		self.assertIsInstance(res, CriticResult)
		self.assertGreater(res.scores.groundedness, 0.5)

	def test_hallucinated_citations_trigger_retry(self) -> None:
		"""Citations whose quotes don't appear in the retrieved chunks = low groundedness."""
		critic = SimpleCritic(settings=self.settings)
		contexts = [
			RetrievedItem(
				chunk_id="doc1::chunk0",
				text="We build web applications using React and FastAPI.",
				score=1.0,
			)
		]
		draft = DraftAnswer(
			text="Iteria is built using next.js and ruby on rails.",
			citations=[Citation(chunk_id="doc1::chunk0", quote="built using next.js")],
		)
		res = critic.evaluate(
			"what is the iteria core project?", draft=draft, contexts=contexts
		)
		self.assertIsInstance(res, CriticResult)
		self.assertLess(res.scores.groundedness, 0.3)
		self.assertTrue(res.should_retry)

	def test_neutral_groundedness_when_no_citations(self) -> None:
		"""FIX: zero citations should give neutral (0.5) groundedness, not 0.0."""
		critic = SimpleCritic(settings=self.settings)
		contexts = [
			RetrievedItem(
				chunk_id="doc1::chunk0",
				text="Iteria uses a critic loop to validate answers.",
				score=1.0,
			)
		]
		draft = DraftAnswer(
			text="Iteria validates its answers using a self-correction loop.",
			citations=[],  # no citations at all
		)
		res = critic.evaluate(
			"how does iteria work?", draft=draft, contexts=contexts
		)
		# Groundedness must be neutral (0.5), not penalised as 0.0
		self.assertAlmostEqual(res.scores.groundedness, 0.5, places=5)

	def test_no_context_always_retries(self) -> None:
		"""Zero retrieved context must trigger a retry regardless of the draft."""
		critic = SimpleCritic(settings=self.settings)
		draft = DraftAnswer(text="Some answer.", citations=[])
		res = critic.evaluate("what is iteria?", draft=draft, contexts=[])
		self.assertTrue(res.should_retry)

	def test_configurable_weights_affect_overall(self) -> None:
		"""Custom weights in settings must flow into the overall score formula."""
		settings_high_relevance = Settings(
			critic_weight_groundedness=0.10,
			critic_weight_relevance=0.80,
			critic_weight_completeness=0.10,
		)
		critic = SimpleCritic(settings=settings_high_relevance)
		contexts = [
			RetrievedItem(chunk_id="doc::c0", text="Iteria is a RAG system.", score=1.0)
		]
		# Perfect token match → relevance = 1.0; groundedness neutral (no citations)
		draft = DraftAnswer(text="Iteria is a RAG system.", citations=[])
		res = critic.evaluate("iteria is a RAG system", draft=draft, contexts=contexts)
		# With w_relevance=0.80, overall should be high
		self.assertGreater(res.scores.overall, 0.7)


class TestAlwaysApproveCritic(unittest.TestCase):
	def test_always_returns_approved(self) -> None:
		"""AlwaysApproveCritic must return perfect scores and never retry."""
		critic = AlwaysApproveCritic()
		res = critic.evaluate(
			"any query",
			draft=DraftAnswer(text="any answer", citations=[]),
			contexts=[],
		)
		self.assertEqual(res.scores.overall, 1.0)
		self.assertFalse(res.should_retry)
		self.assertEqual(res.feedback, "Approved.")


class TestGeminiCritic(unittest.TestCase):
	def setUp(self) -> None:
		self.settings = Settings(
			accept_overall_threshold=0.35,
			min_groundedness=0.30,
			min_relevance=0.20,
			min_completeness=0.20,
		)

	@patch("engine.llm.gemini_client.genai.Client")
	def test_success_path(self, mock_genai_client: MagicMock) -> None:
		"""Valid JSON from Gemini should parse into correct scores."""
		mock_instance = MagicMock()
		mock_genai_client.return_value = mock_instance
		mock_response = MagicMock()
		mock_response.text = (
			'{"groundedness": 0.9, "relevance": 0.8, '
			'"completeness": 0.95, "feedback": "Excellent."}'
		)
		mock_instance.models.generate_content.return_value = mock_response

		critic = GeminiCritic(settings=self.settings, api_key="test-key")
		contexts = [
			RetrievedItem(
				chunk_id="doc1::chunk0",
				text="Key components include the Retriever, Generator, and Critic.",
				score=1.0,
			)
		]
		draft = DraftAnswer(
			text="The engine has Retriever, Generator, and Critic.",
			citations=[Citation(chunk_id="doc1::chunk0", quote="Retriever, Generator, and Critic")],
		)
		res = critic.evaluate(
			"what are the key components?", draft=draft, contexts=contexts
		)
		self.assertAlmostEqual(res.scores.groundedness, 0.9, places=5)
		self.assertAlmostEqual(res.scores.relevance, 0.8, places=5)
		self.assertAlmostEqual(res.scores.completeness, 0.95, places=5)
		self.assertFalse(res.should_retry)

	@patch("engine.llm.gemini_client.genai.Client")
	def test_parse_failure_degrades_gracefully(self, mock_genai_client: MagicMock) -> None:
		"""Non-JSON Gemini output should produce a zero-score retry, not a crash."""
		mock_instance = MagicMock()
		mock_genai_client.return_value = mock_instance
		mock_response = MagicMock()
		mock_response.text = "Sorry, I cannot evaluate this."
		mock_instance.models.generate_content.return_value = mock_response

		critic = GeminiCritic(settings=self.settings, api_key="test-key")
		contexts = [RetrievedItem(chunk_id="doc::c0", text="Iteria is RAG.", score=1.0)]
		draft = DraftAnswer(text="Iteria is RAG.", citations=[])
		res = critic.evaluate("what is iteria?", draft=draft, contexts=contexts)

		self.assertEqual(res.scores.overall, 0.0)
		self.assertTrue(res.should_retry)
		self.assertIn("fail", res.feedback.lower())

	@patch("engine.llm.gemini_client.genai.Client")
	def test_api_error_degrades_gracefully(self, mock_genai_client: MagicMock) -> None:
		"""FIX: API / network exception must not crash the engine — returns reject result."""
		mock_instance = MagicMock()
		mock_genai_client.return_value = mock_instance
		mock_instance.models.generate_content.side_effect = ConnectionError("timeout")

		critic = GeminiCritic(settings=self.settings, api_key="test-key")
		contexts = [RetrievedItem(chunk_id="doc::c0", text="Iteria is RAG.", score=1.0)]
		draft = DraftAnswer(text="Iteria is RAG.", citations=[])

		# Must NOT raise — must return a graceful CriticResult
		res = critic.evaluate("what is iteria?", draft=draft, contexts=contexts)
		self.assertIsInstance(res, CriticResult)
		self.assertTrue(res.should_retry)
		self.assertIn("error", res.feedback.lower())

	def test_no_context_early_return(self) -> None:
		"""Zero contexts should return immediately without calling the API."""
		critic = GeminiCritic(settings=self.settings, api_key="test-key")
		res = critic.evaluate(
			"any query",
			draft=DraftAnswer(text="any answer", citations=[]),
			contexts=[],
		)
		self.assertTrue(res.should_retry)
		self.assertIn("No context", res.feedback)


if __name__ == "__main__":
	unittest.main()
