"""Feed replay protection is per signing key (sm_75 fork).

The fork's feed and the upstream feed are signed by different keys and number their own releases. This machine already
accepted upstream's sequence 170, so a global counter refused the fork's feed (sequence 1) as a replay; pushing the
fork's sequence to 1000 instead would refuse every later upstream feed (currently ~172). The sequence floor is therefore
kept per signing key: the fork's low sequence is accepted, a replay of the same key is still refused, and ``feed.sequence``
stays the fork's low number so an unmodified upstream installer (which reads that single field) still accepts its newer feed.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from strata_control import feed as feedmod, signing, updater
from tests.terminal import update_fixture as fx


def _document(sequence: int) -> dict:
    return {"schema_version": 1, "feed": "strata-updates", "channel": "stable", "sequence": sequence,
            "generated_at": "2026-10-15T00:00:00Z", "expires_at": None}


def _publish(folder: Path, key: dict, sequence: int) -> tuple[bytes, bytes]:
    payload = (json.dumps(_document(sequence), indent=1, sort_keys=True) + "\n").encode()
    signature = json.dumps(signing.sign_bytes(key, payload)).encode()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "strata-feed.json").write_bytes(payload)
    (folder / "strata-feed.json.sig").write_bytes(signature)
    return payload, signature


class PerKeySequence(unittest.TestCase):
    def test_a_feed_of_another_key_is_not_refused_by_the_accepted_sequence_of_the_first_key(self):
        upstream, fork = fx.make_key(), fx.make_key()
        raw = (json.dumps(_document(1), indent=1, sort_keys=True) + "\n").encode()
        signature = json.dumps(signing.sign_bytes(fork, raw)).encode()
        trusted = {**fx.trusted_of(upstream), **fx.trusted_of(fork)}
        feed = feedmod.verify_and_parse(raw, signature, source="fork/strata-feed.json", trusted=trusted,
                                        last_sequences={upstream["key_id"]: 170})
        self.assertEqual((feed.sequence, feed.key_id), (1, fork["key_id"]))
        # the same key's older feed is still a replay
        with self.assertRaises(feedmod.FeedDowngrade):
            feedmod.verify_and_parse(raw, signature, source="fork/strata-feed.json", trusted=trusted,
                                     last_sequences={fork["key_id"]: 2})

    def test_fork_then_upstream_then_fork_keeps_both_counters(self):
        upstream, fork = fx.make_key(), fx.make_key()
        trusted = {**fx.trusted_of(upstream), **fx.trusted_of(fork)}
        with tempfile.TemporaryDirectory() as t:
            base = Path(t)
            components = base / "components"
            (components / ".updates").mkdir(parents=True)
            (components / ".updates" / "state.json").write_text(json.dumps(
                {"feed": {"sequence": 170, "key_id": upstream["key_id"], "source": "https://upstream.example/release",
                          "channel": "stable"}}))

            fork1 = base / "fork1"
            fork1_payload, fork1_sig = _publish(fork1, fork, 1)
            state = updater.State(components)
            ctx = updater.Context(components=components, source=str(fork1), trusted=trusted, hardware={})
            loaded = updater.open_feed(ctx, state)
            self.assertEqual((loaded.sequence, loaded.key_id), (1, fork["key_id"]))
            state.save()
            saved = json.loads(state.path.read_text())
            self.assertEqual(saved["feed"]["sequence"], 1, "feed.sequence stays the fork's low number for the upstream installer")
            self.assertEqual(saved["feed"]["key_id"], fork["key_id"])
            self.assertEqual(saved["feed"]["sequences"], {upstream["key_id"]: 170, fork["key_id"]: 1})

            # what an unmodified upstream installer does later: one global number from state.feed.sequence
            upstream172 = base / "upstream172"
            up_payload, up_sig = _publish(upstream172, upstream, 172)
            legacy_last = json.loads(state.path.read_text())["feed"]["sequence"]
            accepted = feedmod.verify_and_parse(up_payload, up_sig, source="https://upstream.example/release",
                                                trusted=trusted, last_sequence=legacy_last)
            self.assertEqual(accepted.sequence, 172)

            # the fork's own updater accepts upstream 172 too (its key's counter is 170), then fork 2 (its key's counter is 1)
            state = updater.State(components)
            loaded = updater.open_feed(updater.Context(components=components, source=str(upstream172), trusted=trusted,
                                                       hardware={}), state)
            self.assertEqual(loaded.sequence, 172)
            state.save()
            saved = json.loads(state.path.read_text())
            self.assertEqual(saved["feed"]["sequences"], {upstream["key_id"]: 172, fork["key_id"]: 1})

            fork2 = base / "fork2"
            _publish(fork2, fork, 2)
            state = updater.State(components)
            loaded = updater.open_feed(updater.Context(components=components, source=str(fork2), trusted=trusted,
                                                       hardware={}), state)
            self.assertEqual(loaded.sequence, 2)
            state.save()
            saved = json.loads(state.path.read_text())
            self.assertEqual(saved["feed"]["sequence"], 2)
            self.assertEqual(saved["feed"]["sequences"], {upstream["key_id"]: 172, fork["key_id"]: 2})

            # a replay of either key's older feed is refused
            with self.assertRaises(feedmod.FeedDowngrade):
                updater.open_feed(updater.Context(components=components, source=str(fork1), trusted=trusted,
                                                  hardware={}), updater.State(components))
            upstream171 = base / "upstream171"
            _publish(upstream171, upstream, 171)
            with self.assertRaises(feedmod.FeedDowngrade):
                updater.open_feed(updater.Context(components=components, source=str(upstream171), trusted=trusted,
                                                  hardware={}), updater.State(components))

    def test_a_legacy_state_without_a_key_id_keeps_the_single_number_guard(self):
        self.assertEqual(updater.accepted_feed_sequences({"sequence": 170, "key_id": "abc"}), {"abc": 170})
        self.assertEqual(updater.accepted_feed_sequences({"sequences": {"abc": 170}, "sequence": 3, "key_id": "def"}),
                         {"abc": 170, "def": 3})
        self.assertEqual(updater.accepted_feed_sequences({"sequence": 170}), {})
        self.assertEqual(updater.accepted_feed_sequences(None), {})


if __name__ == "__main__":
    unittest.main()
