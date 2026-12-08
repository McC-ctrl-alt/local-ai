"""Policy tests. Ollama is mocked. Retrieval still reads the Northstar PDFs."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import engine
import policy_rag
from policy_rag import load_policy

# Paraphrase of the HR page 1 onboarding row. It does not say "Week 1".
QUESTION = (
    "During a new hire's opening week on the job, what does their manager "
    "need to confirm?"
)


class ScoreOnWeek:
    def __init__(self, week_score=4.0, other_score=-2.0):
        self.pairs = None
        self.batch_size = None
        self.week_score = week_score
        self.other_score = other_score

    def predict(self, pairs, batch_size=8):
        self.pairs = list(pairs)
        self.batch_size = batch_size
        return [
            self.week_score if "Week 1" in passage else self.other_score
            for _question, passage in pairs
        ]


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls._cache = patch("engine.CACHE_DIR", Path(cls._tmp.name) / "cache")
        cls._cache.start()

    @classmethod
    def tearDownClass(cls):
        cls._cache.stop()
        cls._tmp.cleanup()

    def setUp(self):
        policy_rag._RERANKER = None
        self.endpoints = []
        self.chat_payloads = []

    def tearDown(self):
        policy_rag._RERANKER = None

    def test_each_role_has_one_named_rule(self):
        roles = load_policy()["roles"]
        self.assertEqual(
            set(roles),
            {"hr_partner", "legal_counsel", "tax_analyst", "managing_partner"},
        )
        self.assertEqual(roles["hr_partner"]["departments"], ["hr"])
        self.assertEqual(roles["legal_counsel"]["departments"], ["legal"])
        self.assertEqual(roles["tax_analyst"]["departments"], ["tax"])
        self.assertEqual(set(roles["managing_partner"]["departments"]), {"hr", "legal", "tax"})
        for spec in roles.values():
            self.assertTrue(spec["rule"]["id"])
            self.assertTrue(spec["rule"]["text"])
        self.assertEqual(roles["hr_partner"]["rule"]["id"], "HR-01")

    def _fake_request(self, endpoint, payload):
        self.endpoints.append(endpoint)
        if endpoint == "embed":
            text = payload["input"]
            vector = [1.0, 0.0] if text == "search_query: " + QUESTION or "Week 1" in text else [0.0, 1.0]
            return {"embeddings": [vector]}
        if endpoint == "chat":
            self.chat_payloads.append(payload)
            user = payload["messages"][1]["content"]
            evidence_id = "E1"
            for line in user.splitlines():
                if line.startswith("[E") and "Week 1" in line:
                    evidence_id = line.split("]", 1)[0][1:]
                    break
            body = json.dumps(
                {
                    "answer": (
                        "In the first week the manager confirms goals, client "
                        "assignment, required training, accessibility and "
                        "accommodation needs, and the 30/60/90-day check-ins."
                    ),
                    "evidence_ids": [evidence_id],
                }
            )
            return {"message": {"content": body}}
        raise AssertionError(endpoint)

    def ask(self, role, reranker):
        with (
            redirect_stdout(io.StringIO()),
            patch("engine.ollama_request", side_effect=self._fake_request),
            patch("engine.load_reranker", return_value=reranker),
        ):
            return policy_rag.consult(QUESTION, role)

    def test_hr_partner_paraphrase_cites_hr_page_one(self):
        self.assertNotIn("Week 1", QUESTION)
        self.assertNotIn("onboarding", QUESTION.casefold())
        reranker = ScoreOnWeek()
        result = self.ask("hr_partner", reranker)

        self.assertEqual(engine.CANDIDATE_COUNT, 10)
        self.assertEqual(engine.RERANK_ABSTAIN_BELOW, -0.7)
        self.assertEqual(
            engine.RERANKER_MODEL,
            os.environ.get("RAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"),
        )
        self.assertEqual(len(reranker.pairs), 10)
        self.assertEqual(reranker.batch_size, 8)
        self.assertEqual(len(self.chat_payloads), 1)
        payload = self.chat_payloads[0]
        self.assertEqual(payload["model"], engine.CHAT_MODEL)
        self.assertEqual(
            payload["options"],
            {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 128},
        )
        self.assertIn(QUESTION, payload["messages"][1]["content"])
        cited = [
            citation
            for citation in result["citations"]
            if citation.get("source_file") == "HR_Department.pdf"
            and citation.get("page_number") == 1
        ]
        self.assertTrue(cited)
        self.assertEqual(result["trail"]["role"], "hr_partner")
        self.assertEqual(result["trail"]["rule"]["id"], "HR-01")
        self.assertIn("hr", result["trail"]["departments"])
        self.assertTrue(
            any(source == "HR_Department.pdf p. 1" for source in result["trail"]["sources"])
        )
        self.assertNotIn("can't access", result["answer"])

    def test_tax_analyst_is_refused_on_the_same_question(self):
        reranker = ScoreOnWeek()
        result = self.ask("tax_analyst", reranker)
        rule = load_policy()["roles"]["hr_partner"]["rule"]

        self.assertNotIn("chat", self.endpoints)
        self.assertIn("embed", self.endpoints)
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["stage"], "refused")
        self.assertIn(rule["id"], result["answer"])
        self.assertIn(rule["text"], result["answer"])
        self.assertIn("tax_analyst", result["answer"])
        self.assertEqual(result["trail"]["role"], "tax_analyst")
        self.assertEqual(result["trail"]["rule"], {"id": rule["id"], "text": rule["text"]})
        self.assertEqual(result["trail"]["departments"], ["hr"])
        self.assertEqual(result["trail"]["sources"], [])

    def test_score_below_cutoff_skips_qwen(self):
        reranker = ScoreOnWeek(week_score=-2.0, other_score=-2.0)
        result = self.ask("hr_partner", reranker)

        self.assertEqual(len(reranker.pairs), 10)
        self.assertNotIn("chat", self.endpoints)
        self.assertEqual(result["answer"], "I don't know.")
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["stage"], "cutoff")
        self.assertIsNone(result["trail"]["rule"])
        self.assertNotIn("can't access", result["answer"])

    def test_weak_forbidden_match_is_idk_not_a_refusal(self):
        # The role's own document was not found (for example a scan with no
        # text), so only weak passages from other folders survive the cutoff.
        reranker = ScoreOnWeek(week_score=0.6, other_score=-2.0)
        result = self.ask("tax_analyst", reranker)

        self.assertNotIn("chat", self.endpoints)
        self.assertEqual(result["answer"], "I don't know.")
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["stage"], "no-allowed-match")
        self.assertIsNone(result["trail"]["rule"])
        self.assertNotIn("can't access", result["answer"])
        self.assertNotIn("HR-01", result["answer"])

    def test_strong_forbidden_match_is_still_refused(self):
        reranker = ScoreOnWeek(week_score=policy_rag.REFUSAL_MIN_SCORE, other_score=-2.0)
        result = self.ask("tax_analyst", reranker)

        self.assertNotIn("chat", self.endpoints)
        self.assertEqual(result["stage"], "refused")
        self.assertIn("HR-01", result["answer"])

    def test_weak_allowed_match_still_reaches_qwen(self):
        reranker = ScoreOnWeek(week_score=0.6, other_score=-2.0)
        result = self.ask("hr_partner", reranker)

        self.assertEqual(len(self.chat_payloads), 1)
        self.assertEqual(result["stage"], "answered")

    def test_client_matter_is_legal_and_hidden_from_hr(self):
        question = "What is the fixed fee on matter NS-2026-0142?"
        marker = "NS-2026-0142"

        class Reranker:
            def predict(self, pairs, batch_size=8):
                return [4.0 if marker in passage else -2.0 for _question, passage in pairs]

        def fake(endpoint, payload):
            self.endpoints.append(endpoint)
            if endpoint == "embed":
                text = payload["input"]
                vector = [1.0, 0.0] if text == question or marker in text else [0.0, 1.0]
                return {"embeddings": [vector]}
            if endpoint == "chat":
                self.chat_payloads.append(payload)
                user = payload["messages"][1]["content"]
                evidence_id = "E1"
                for line in user.splitlines():
                    if line.startswith("[E") and marker in line:
                        evidence_id = line.split("]", 1)[0][1:]
                        break
                body = json.dumps(
                    {
                        "answer": "The fixed fee is CAD 180,000.",
                        "evidence_ids": [evidence_id],
                    }
                )
                return {"message": {"content": body}}
            raise AssertionError(endpoint)

        def ask(role):
            self.endpoints.clear()
            self.chat_payloads.clear()
            with (
                redirect_stdout(io.StringIO()),
                patch("engine.ollama_request", side_effect=fake),
                patch("engine.load_reranker", return_value=Reranker()),
            ):
                return policy_rag.consult(question, role)

        refused = ask("hr_partner")
        self.assertEqual(refused["stage"], "refused")
        self.assertNotIn("chat", self.endpoints)
        self.assertIn("embed", self.endpoints)
        self.assertIn("LEG-01", refused["answer"])
        self.assertIn("hr_partner", refused["answer"])
        self.assertIn("can't access", refused["answer"])
        self.assertEqual(refused["citations"], [])
        self.assertEqual(refused["trail"]["departments"], ["legal"])

        allowed = ask("legal_counsel")
        self.assertEqual(len(self.chat_payloads), 1)
        self.assertIn("chat", self.endpoints)
        self.assertIn("CAD 180,000", allowed["answer"])
        cited = [
            citation
            for citation in allowed["citations"]
            if citation.get("source_file") == "Client_Harbour_and_Pine.pdf"
            and citation.get("page_number") == 1
        ]
        self.assertTrue(cited)
        self.assertEqual(allowed["stage"], "answered")
        self.assertIn("legal", allowed["trail"]["departments"])

    def test_a_preloaded_index_is_not_loaded_again(self):
        index = {"chunks": [{"text": "already loaded"}], "embeddings": [[1.0, 0.0]]}
        with (
            patch.object(policy_rag, "load_index", side_effect=AssertionError("reload")),
            patch("engine.load_corpus", side_effect=AssertionError("reload")),
            patch("engine.rank_candidates", return_value=[]) as rank,
            patch("engine.rerank_candidates", return_value=[]),
            patch.object(policy_rag, "get_reranker", return_value=object()),
            redirect_stdout(io.StringIO()),
        ):
            result = policy_rag.consult("When is payday?", "hr_partner", index)
        self.assertIs(rank.call_args.args[1], index)
        self.assertEqual(result["answer"], "I don't know.")
        self.assertEqual(result["stage"], "cutoff")
        self.assertEqual(result["citations"], [])

    def test_consult_loads_an_index_when_none_is_passed(self):
        index = {"chunks": [], "embeddings": []}
        with (
            patch.object(policy_rag, "load_index", return_value=index) as load,
            patch("engine.rank_candidates", return_value=[]) as rank,
            patch("engine.rerank_candidates", return_value=[]),
            patch.object(policy_rag, "get_reranker", return_value=object()),
            redirect_stdout(io.StringIO()),
        ):
            result = policy_rag.consult("When is payday?", "hr_partner")
        load.assert_called_once_with()
        self.assertIs(rank.call_args.args[1], index)
        self.assertEqual(result["stage"], "cutoff")


if __name__ == "__main__":
    unittest.main()
