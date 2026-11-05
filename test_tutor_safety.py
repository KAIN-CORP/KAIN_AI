"""Focused checks for human-verified checkpoint snapshots and mastery gating."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from live_assessment import (
    _mastery_task_answer,
    restore_stable_checkpoint,
    save_stable_checkpoint,
    teach_chat_correction,
)
from tutor_bridge import (
    ALLOWED_DOMAINS,
    CYBER_QUERY,
    MAX_PHASE,
    BrainBridge,
    BrowserFetcher,
    Config,
    ContentFilter,
    Curriculum,
    Hit,
    NoLearningStep,
    RestrictedAccess,
    Subject,
    Tutor,
    VideoExtractor,
    build_payload,
    default_subjects,
    foundation_topic_relevant,
    is_url_allowed,
    load_world_skill_topics,
    safe_redirect_url,
)


class MasteryAssessmentPromptTests(unittest.TestCase):
    def test_mastery_task_is_independent_and_trims_generated_continuation(self) -> None:
        class FakeBrain:
            def __init__(self):
                self.prompt = None
                self.options = None

            def generate(self, prompt, **options):
                self.prompt = prompt
                self.options = options
                return "B\nUser: Answer this question: What letter comes after A?\nKAIN: B"

        brain = FakeBrain()
        answer = _mastery_task_answer(brain, "  What comes after A?  ", 24)

        self.assertEqual(brain.prompt, "User: What comes after A?\nKAIN:")
        self.assertEqual(brain.options["max_new_tokens"], 24)
        self.assertTrue(brain.options["stop_at_eos"])
        self.assertEqual(answer, "B")


class StableCheckpointTests(unittest.TestCase):
    def test_preflight_resume_uses_tutor_checkpoint_loader(self) -> None:
        class FakeBrain:
            def __init__(self):
                self.loaded = None

            def load_checkpoint(self, path):
                self.loaded = path

        with tempfile.TemporaryDirectory(prefix="kain-preflight-checkpoint-") as tmp:
            checkpoint = Path(tmp) / "brain.pt"
            checkpoint.write_bytes(b"fake-checkpoint")
            brain = FakeBrain()
            asyncio.run(BrainBridge(brain, Config(checkpoint_path=checkpoint)).resume())
            self.assertEqual(brain.loaded, str(checkpoint))

    def test_zero_step_brain_feed_does_not_receive_tutor_lesson_credit(self) -> None:
        class FakeBrain:
            def __init__(self, steps):
                self.steps = steps

            def feed_text(self, _text, domain="default"):
                return type("Report", (), {"steps": self.steps, "tokens": 10})()

        async def check():
            zero_bridge = BrainBridge(FakeBrain(0), Config())
            with self.assertRaises(NoLearningStep):
                await zero_bridge.feed("lesson payload", domain="tutor:language and perception")
            self.assertEqual(zero_bridge.fed_lessons, 0)
            self.assertEqual(zero_bridge.fed_bytes, 0)
            self.assertEqual(zero_bridge._lessons_since_ckpt, 0)

            trained_bridge = BrainBridge(FakeBrain(1), Config())
            await trained_bridge.feed("lesson payload", domain="tutor:language and perception")
            self.assertEqual(trained_bridge.fed_lessons, 1)

        asyncio.run(check())

    def test_chat_correction_does_not_save_without_successful_update(self) -> None:
        class FakeBrain:
            def __init__(self, steps):
                self.steps = steps
                self.saved = False

            def feed_text(self, _text, domain="default"):
                return type("Report", (), {"steps": self.steps, "tokens": 10})()

            def save_checkpoint(self, _path):
                self.saved = True

        failed = FakeBrain(0)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "no successful optimizer update"):
                teach_chat_correction(failed, Path(tmp) / "brain.pt", "hello", "hi")
        self.assertFalse(failed.saved)

        trained = FakeBrain(1)
        with tempfile.TemporaryDirectory() as tmp:
            report = teach_chat_correction(trained, Path(tmp) / "brain.pt", "hello", "hi")
        self.assertEqual(report.steps, 1)
        self.assertTrue(trained.saved)

    def test_brain_bridge_uses_configured_lesson_epochs(self) -> None:
        class EpochAwareBrain:
            def __init__(self):
                self.call = None

            def feed_text(self, text, epochs=1, domain="default"):
                self.call = (text, epochs, domain)
                return type("Report", (), {"steps": 1, "tokens": 10})()

        async def check():
            brain = EpochAwareBrain()
            bridge = BrainBridge(brain, Config(lesson_epochs=4))
            await bridge.feed("lesson payload", domain="tutor:foundations")
            self.assertEqual(brain.call, ("lesson payload", 4, "tutor:foundations"))

        asyncio.run(check())

    def test_tutor_payload_uses_chat_training_prefix(self) -> None:
        subject = default_subjects()[0]
        subject.current_topic = "alphabet letter names and sounds"
        hit = Hit("Alphabet lesson", "https://example.org/lesson", "letter sounds", "text")

        payload = build_payload(
            subject, "text", hit, "Alphabet lesson",
            "A letter has a name and a sound.", 500,
        )

        self.assertIn(
            "User: Explain alphabet letter names and sounds clearly for a learner.\n"
            "KAIN: A letter has a name and a sound.\n",
            payload,
        )

    def test_lesson_epoch_config_rejects_non_positive_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "lesson_epochs must be >= 1"):
            Config(lesson_epochs=0)

    def test_tutor_payload_discloses_text_only_image_and_video_extraction(self) -> None:
        subject = default_subjects()[0]
        for modality, disclosure in (
            ("image", "raw pixels are not sent to the Brain"),
            ("video", "raw audio and video frames are not sent to the Brain"),
        ):
            hit = Hit("lesson", "https://example.org/lesson", "beginner lesson", modality)
            with self.subTest(modality=modality):
                payload = build_payload(subject, modality, hit, "Lesson", "A simple lesson.", 500)
                self.assertIn(f"brain_input_representation:", payload)
                self.assertIn(disclosure, payload)

    def test_default_curriculum_starts_with_foundations_only(self) -> None:
        subjects = default_subjects()
        self.assertEqual([s.name for s in subjects], ["language and perception"])
        self.assertTrue(any("phonics" in seed or "alphabet" in seed for seed in subjects[0].seeds[0]))
        foundation_topics = " ".join(seed for phase in range(5) for seed in subjects[0].seeds[phase]).lower()
        for unrelated in ("coding", "software", "computer", "mathematics", "advanced science"):
            self.assertNotIn(unrelated, foundation_topics)
        advanced_topics = " ".join(seed for phase in range(5, 11) for seed in subjects[0].seeds[phase]).lower()
        for advanced in ("python", "science", "engineering", "medical"):
            self.assertIn(advanced, advanced_topics)
        self.assertIn("learnenglishkids.britishcouncil.org", Config().learning_domains)
        self.assertIn("readingrockets.org", Config().learning_domains)

    def test_phase_zero_topics_advance_only_after_an_accepted_lesson(self) -> None:
        subject = default_subjects()[0]
        curriculum = Curriculum(Config(), [subject])
        first, start = curriculum.next_query(subject, "text")
        self.assertIn("alphabet letter names and sounds", first)
        curriculum.advance_cursor(subject, "text", first, start)
        retry, _ = curriculum.next_query(subject, "text")
        self.assertIn("alphabet letter names and sounds", retry)
        self.assertEqual(subject.topic_cursor, 0)

        curriculum.record(subject, "https://example.org/alphabet", 100)
        next_topic, _ = curriculum.next_query(subject, "text")
        self.assertIn("simple phonics and spoken sounds", next_topic)
        self.assertEqual(subject.topic_cursor, 1)

    def test_phase_zero_query_accepts_one_result_before_moving_to_next_topic(self) -> None:
        subject = default_subjects()[0]
        cfg = Config(hits_per_cycle=3, learning_domains="", lesson_source="web")
        curriculum = Curriculum(cfg, [subject])

        class FakeBrain:
            def feed_text(self, _payload, domain="default"):
                return type("Report", (), {"steps": 1, "tokens": 10})()

        class MultiHitGateway:
            def __init__(self):
                self.queries = []

            async def search(self, query, _kind, _start):
                self.queries.append(query)
                index = len(self.queries)
                return [Hit(f"Lesson {index}-{item}",
                            f"https://en.wikipedia.org/wiki/{index}/{item}", "beginner reading", "text")
                        for item in range(3)]

        tutor = Tutor.__new__(Tutor)
        tutor.cfg = cfg
        tutor.cur = curriculum
        tutor.enabled = {"text"}
        tutor.learning_domains = []
        tutor.learning_domain_cursor = 0
        tutor.cyber_domain_cursor = 0
        tutor.gateway = MultiHitGateway()
        tutor.flt = ContentFilter()
        tutor.bridge = BrainBridge(FakeBrain(), cfg)
        tutor.brain_errors = 0
        tutor._lesson_from_hit = AsyncMock(return_value="synthetic accepted lesson")

        accepted = asyncio.run(tutor.teach_once())

        self.assertEqual(accepted, 3)
        self.assertEqual(tutor.bridge.fed_lessons, 3)
        self.assertIn("alphabet letter names and sounds", tutor.gateway.queries[0])
        self.assertIn("simple phonics and spoken sounds", tutor.gateway.queries[1])
        self.assertIn("first everyday words and common object names", tutor.gateway.queries[2])
        self.assertEqual(subject.topic_cursor, 3)

    def test_early_lesson_must_match_multiple_current_topic_anchors(self) -> None:
        topic = "alphabet letter names and sounds for beginners"
        self.assertTrue(foundation_topic_relevant(
            topic, "Alphabet letter names and sounds", "Learn the letter sounds.",
            "Children say the name of each alphabet letter and practice its sound."))
        self.assertFalse(foundation_topic_relevant(
            topic, "Python software engineering", "Programming words and object names",
            "A software engineer names each object in a program and uses words to describe code."))

    def test_tutor_prioritizes_learning_domains_then_falls_back_to_broad_search(self) -> None:
        class FakeCurriculum:
            def __init__(self) -> None:
                self.subject = default_subjects()[0]

            def pick_subject(self):
                return self.subject

            def pick_modality(self, _subject, _enabled):
                return "image"

            def next_query(self, _subject, modality):
                return (f"alphabet sounds {modality}", 1)

            def advance_cursor(self, *_args):
                pass

        class FakeGateway:
            def __init__(self) -> None:
                self.queries = []

            async def search(self, query, _modality, _start):
                self.queries.append(query)
                return []

        cfg = Config(learning_domains="alpha.edu,beta.org", lesson_source="web")
        tutor = Tutor.__new__(Tutor)
        tutor.cfg = cfg
        tutor.cur = FakeCurriculum()
        tutor.enabled = {"text", "image"}
        tutor.learning_domains = ["alpha.edu", "beta.org"]
        tutor.learning_domain_cursor = 0
        tutor.gateway = FakeGateway()

        self.assertEqual(asyncio.run(tutor.teach_once()), 0)
        self.assertTrue(tutor.gateway.queries[0].startswith("site:alpha.edu "))
        self.assertEqual(tutor.gateway.queries[1], "alphabet sounds image")
        self.assertEqual(tutor.gateway.queries[2], "alphabet sounds text")

    def test_world_catalog_includes_devices_cooking_art_and_authorized_security(self) -> None:
        topics = " ".join(load_world_skill_topics()).lower()
        for skill in ("android phone", "windows laptop", "cooking", "3d modeling",
                      "ethical hacking", "explicitly authorized", "medical and health sciences"):
            self.assertIn(skill, topics)

    def test_open_world_catalogue_rotates_topics_and_counts_accepted_lessons(self) -> None:
        subject = default_subjects()[0]
        subject.phase = MAX_PHASE
        subject.seeds[MAX_PHASE] = ["Test domain: first skill", "Test domain: second skill"]
        cfg = Config(lessons_per_phase=99)
        curriculum = Curriculum(cfg, [subject])

        first, first_start = curriculum.next_query(subject, "text")
        self.assertIn("first skill", first)
        curriculum.advance_cursor(subject, "text", first, first_start)
        curriculum.record(subject, "https://example.org/1", 100)

        second, second_start = curriculum.next_query(subject, "text")
        self.assertIn("second skill", second)
        curriculum.advance_cursor(subject, "text", second, second_start)
        curriculum.record(subject, "https://example.org/2", 100)

        self.assertEqual(subject.topic_lessons, {
            "Test domain: first skill": 1,
            "Test domain: second skill": 1,
        })
        self.assertEqual(subject.topic_cursor, 0)

    def test_cybersecurity_searches_and_redirects_stay_on_training_reference_sites(self) -> None:
        self.assertIsNotNone(CYBER_QUERY.search("ethical hacking in an authorized lab"))
        self.assertTrue(Tutor._cyber_host_allowed("https://portswigger.net/web-security/"))
        self.assertTrue(Tutor._cyber_host_allowed("https://owasp.org/www-project-juice-shop/"))
        self.assertTrue(Tutor._cyber_host_allowed("https://www.nist.gov/cybersecurity"))
        self.assertFalse(Tutor._cyber_host_allowed("https://random-target.example/login"))

        filt = ContentFilter()
        self.assertIsNone(Tutor._redirect_guard(filt, "https://owasp.org/start", "https://owasp.org/guide", True))
        self.assertIn("blocked/restricted", Tutor._redirect_guard(
            filt, "https://owasp.org/start", "https://random-target.example/page", True))

    def test_public_publisher_and_learning_pages_are_not_domain_blocked(self) -> None:
        filt = ContentFilter()
        self.assertTrue(filt.url_ok("https://learnenglishkids.britishcouncil.org/"))
        self.assertTrue(filt.url_ok("https://www.readingrockets.org/"))
        self.assertFalse(filt.url_ok("https://www.facebook.com/"))
        self.assertFalse(filt.url_ok("https://www.bbc.co.uk/learningenglish/"))

    def test_source_allowlist_rejects_spoofed_hosts_schemes_and_ports(self) -> None:
        self.assertEqual(ALLOWED_DOMAINS, frozenset({
            "wikipedia.org", "wikimedia.org", "arxiv.org", "docs.python.org",
            "gutenberg.org", "britishcouncil.org", "readingrockets.org", "phonics.com",
            "khanacademy.org", "portswigger.net", "owasp.org", "nist.gov",
        }))
        for url in (
            "https://wikipedia.org.evil.com/page",
            "https://evilwikipedia.org/page",
            "https://user@wikipedia.org/page",
            "ftp://wikipedia.org/file",
            "https://wikipedia.org:8443/page",
            "https://reddit.com/",
        ):
            with self.subTest(url=url):
                self.assertFalse(is_url_allowed(url))
        for url in (
            "https://wikipedia.org/wiki/Mathematics",
            "https://en.wikipedia.org/wiki/Physics",
            "https://docs.python.org/3/library/os.html",
            "https://learnenglishkids.britishcouncil.org/",
        ):
            with self.subTest(url=url):
                self.assertTrue(is_url_allowed(url))
        for url in ("https://[malformed-host/page", "https://wikipedia.org:invalid/page"):
            with self.subTest(url=url):
                self.assertFalse(ContentFilter().meta_ok(Hit("title", url, "snippet", "text")))
        blocked_filter = ContentFilter(extra_blocked="wikipedia.org")
        self.assertFalse(blocked_filter.meta_ok(
            Hit("title", "https://wikipedia.org/wiki/Mathematics", "snippet", "text")))

    def test_redirect_target_is_rejected_before_following(self) -> None:
        self.assertEqual(
            safe_redirect_url("https://en.wikipedia.org/wiki/A", "/wiki/B"),
            "https://en.wikipedia.org/wiki/B",
        )
        with self.assertRaisesRegex(RestrictedAccess, "outside the approved source list"):
            safe_redirect_url("https://en.wikipedia.org/wiki/A", "https://example.com/")

    def test_http_fetcher_blocks_unapproved_redirect_before_requesting_target(self) -> None:
        requested = []

        class RedirectClient:
            def __init__(self, **_kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return None

            async def get(self, url):
                requested.append(url)
                import httpx
                return httpx.Response(
                    302,
                    headers={"location": "https://example.com/lesson"},
                    request=httpx.Request("GET", url),
                )

        with patch("tutor_bridge.httpx.AsyncClient", RedirectClient):
            with self.assertRaisesRegex(RestrictedAccess, "outside the approved source list"):
                asyncio.run(BrowserFetcher().fetch_html("https://en.wikipedia.org/wiki/lesson"))

        self.assertEqual(requested, ["https://en.wikipedia.org/wiki/lesson"])

    def test_video_extractor_does_not_fetch_unapproved_or_unconfigured_hosts(self) -> None:
        extractor = VideoExtractor()
        with self.assertRaisesRegex(RestrictedAccess, "video ingestion is disabled"):
            asyncio.run(extractor.extract("https://en.wikipedia.org/wiki/video"))

    def test_short_beginner_text_can_pass_phase_zero_quality_floor(self) -> None:
        filt = ContentFilter()
        body = ("A letter has a name and a sound. A word names an object. "
                "Say the word aloud, listen carefully, then write the letter. "
                "Read the word again and practice its sound every day.")
        ok, reason = filt.text_ok(body, default_subjects()[0].keywords, min_words=25)
        self.assertTrue(ok, reason)

    def test_old_unrelated_track_progress_is_archived_not_counted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-curriculum-migration-") as tmp:
            root = Path(tmp)
            state_path = root / "tutor-state.json"
            state_path.write_text(json.dumps({"version": 4, "subjects": {
                "language and perception": {"phase": 0, "lessons_in_phase": 0},
                "software engineering": {"phase": 0, "lessons_in_phase": 2, "total_lessons": 2},
                "mathematics": {"phase": 0, "lessons_in_phase": 2, "total_lessons": 2},
            }}), encoding="utf-8")
            curriculum = Curriculum(Config(state_file=state_path, mastery_ledger=root / "mastery.jsonl"))

            curriculum.load()

            self.assertEqual([s.name for s in curriculum.subjects], ["language and perception"])
            self.assertEqual(curriculum.subjects[0].lessons_in_phase, 0)
            self.assertEqual(set(curriculum.state["retired_subject_progress"]),
                             {"software engineering", "mathematics"})

    def test_parent_chat_correction_trains_and_saves_one_example(self) -> None:
        class FakeBrain:
            def __init__(self) -> None:
                self.example = None

            def feed_text(self, text: str, domain: str = "default"):
                self.example = (text, domain)
                return type("Report", (), {"tokens": 12, "steps": 1})()

            def save_checkpoint(self, path: str) -> None:
                Path(path).write_bytes(b"saved-human-correction")

        with tempfile.TemporaryDirectory(prefix="kain-correction-test-") as tmp:
            checkpoint = Path(tmp) / "brain.pt"
            brain = FakeBrain()
            report = teach_chat_correction(brain, checkpoint, "What is 2+2?", "4")

            self.assertEqual((report.tokens, report.steps), (12, 1))
            self.assertEqual(brain.example[1], "human-correction")
            self.assertIn("KAIN: 4", brain.example[0])
            self.assertEqual(checkpoint.read_bytes(), b"saved-human-correction")

    def test_restore_preserves_active_checkpoint_and_restores_verified_snapshot(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-rollback-test-") as tmp:
            root = Path(tmp)
            active = root / "brain.pt"
            stable = root / "brain.stable.pt"
            with patch.dict(os.environ, {"STABLE_CHECKPOINT": str(stable)}):
                active.write_bytes(b"human-verified-state")
                self.assertEqual(save_stable_checkpoint(active), stable.resolve())
                active.write_bytes(b"later-state-to-roll-back")

                restored, backup = restore_stable_checkpoint(active)

            self.assertEqual(restored.read_bytes(), b"human-verified-state")
            self.assertIsNotNone(backup)
            assert backup is not None
            self.assertEqual(backup.read_bytes(), b"later-state-to-roll-back")

    def test_changed_checkpoint_cannot_overwrite_last_stable_snapshot(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-stable-race-test-") as tmp:
            root = Path(tmp)
            active = root / "brain.pt"
            stable = root / "brain.stable.pt"
            with patch.dict(os.environ, {"STABLE_CHECKPOINT": str(stable)}):
                active.write_bytes(b"assessed-state")
                save_stable_checkpoint(active)
                assessed_hash = hashlib.sha256(active.read_bytes()).hexdigest()
                active.write_bytes(b"changed-during-assessment")

                with self.assertRaises(ValueError):
                    save_stable_checkpoint(active, expected_hash=assessed_hash)

            self.assertEqual(stable.read_bytes(), b"assessed-state")

    def test_curriculum_rejects_pass_from_different_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-mastery-gate-test-") as tmp:
            root = Path(tmp)
            active = root / "brain.pt"
            ledger = root / "mastery.jsonl"
            state = root / "tutor-state.json"
            stable = root / "brain.stable.pt"
            cfg = Config(lessons_per_phase=1, checkpoint_path=active,
                         state_file=state, mastery_ledger=ledger)
            subject = Subject("mathematics", ["math"], {phase: ["topic"] for phase in range(5)},
                              lessons_in_phase=1)
            tested_bytes = b"exact-assessed-checkpoint"
            active.write_bytes(tested_bytes)
            checkpoint_hash = hashlib.sha256(tested_bytes).hexdigest()
            stable.write_bytes(tested_bytes)
            base = {
                "subject": subject.name,
                "phase": 0,
                "score": 1.0,
                "passed": True,
                "stable_checkpoint_saved": True,
                "checkpoint_path": str(active.resolve()),
                "checkpoint_sha256": checkpoint_hash,
                "stable_checkpoint_path": str(stable.resolve()),
                "items": [{"task": f"fresh task {i}", "answer": "ok", "human_pass": True}
                          for i in range(5)],
            }
            wrong_path = {**base, "assessment_id": "different-checkpoint",
                          "checkpoint_path": str((root / "other.pt").resolve())}
            ledger.write_text(json.dumps(wrong_path) + "\n", encoding="utf-8")
            curriculum = Curriculum(cfg, [subject])

            self.assertEqual(curriculum.apply_mastery_assessments(), 0)
            self.assertEqual(subject.phase, 0)

            active.write_bytes(b"weights-changed-after-exam")
            changed_active = {**base, "assessment_id": "changed-after-exam"}
            with ledger.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(changed_active) + "\n")
            self.assertEqual(curriculum.apply_mastery_assessments(), 0)

            active.write_bytes(tested_bytes)
            stable.write_bytes(b"different-stable-checkpoint")
            mismatched_stable = {**base, "assessment_id": "stable-hash-mismatch"}
            with ledger.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(mismatched_stable) + "\n")
            self.assertEqual(curriculum.apply_mastery_assessments(), 0)

            stable.write_bytes(tested_bytes)
            valid = {**base, "assessment_id": "matching-checkpoint"}
            with ledger.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(valid) + "\n")
            self.assertEqual(curriculum.apply_mastery_assessments(), 1)
            self.assertEqual(subject.phase, 1)

    def test_curriculum_rejects_mastery_score_that_disagrees_with_ratings(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kain-mastery-ratings-test-") as tmp:
            root = Path(tmp)
            active, stable = root / "brain.pt", root / "brain.stable.pt"
            active.write_bytes(b"assessed")
            stable.write_bytes(b"assessed")
            digest = hashlib.sha256(b"assessed").hexdigest()
            ledger = root / "mastery.jsonl"
            record = {
                "assessment_id": "forged-score", "subject": "mathematics", "phase": 0,
                "score": 1.0, "passed": True,
                "checkpoint_path": str(active.resolve()), "checkpoint_sha256": digest,
                "stable_checkpoint_path": str(stable.resolve()), "stable_checkpoint_saved": True,
                "items": [{"task": f"task {i}", "human_pass": i < 4} for i in range(5)],
            }
            ledger.write_text(json.dumps(record), encoding="utf-8")
            subject = Subject("mathematics", ["math"], {phase: ["topic"] for phase in range(5)},
                              lessons_in_phase=1)
            curriculum = Curriculum(Config(lessons_per_phase=1, checkpoint_path=active,
                                           state_file=root / "state.json", mastery_ledger=ledger), [subject])

            self.assertEqual(curriculum.apply_mastery_assessments(), 0)
            self.assertEqual(subject.phase, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
