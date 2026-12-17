import unittest

import chronos_profile as cp


class Timeline(unittest.TestCase):
    def setUp(self):
        self.data = {
            "run_id": "a",
            "duration": 100,
            "host": [
                [0, 20, "submit", 1],
                [20, 90, "wait", 0],
                [80, 90, "transfer", 0],
                [90, 100, "export", 0],
            ],
            "device": [[10, 60, "projection", 1], [55, 80, "packing", 2]],
        }

    def test_overlap(self):
        self.data["host"].append([21, 22, "submit", 2])
        result = cp.account(self.data, "a", 2)
        self.assertEqual(
            result["device"], {"projection": 45, "packing": 20, "other": 5}
        )
        self.assertEqual(
            result["host"], {"submit": 21, "wait": 59, "transfer": 10, "export": 10}
        )
        self.assertEqual(result["idle"], 30)
        self.assertFalse(result["qualified"])

    def test_identity(self):
        with self.assertRaises(ValueError):
            cp.account(self.data, "b", 2)
        with self.assertRaises(ValueError):
            cp.account(self.data, "a", 2)
        self.data["device"].pop()
        with self.assertRaises(ValueError):
            cp.account(self.data, "a", 2)
        self.data["device"] *= 2
        with self.assertRaises(ValueError):
            cp.account(self.data, "a", 2)

    def test_limits(self):
        for events in ([[100, 10, "other", 1]], [[0, 5, "projection", 1]] * 10001):
            with self.assertRaises(ValueError):
                cp.account({**self.data, "device": events}, "a", 1)

    def test_decision(self):
        capture = {
            "host": {"graph": 30, "wait": 70},
            "device": {"attention": 20, "projection": 80},
            "qualified": True,
        }
        self.assertEqual(cp.recommend([capture] * 6), "device.projection")
        self.assertEqual(cp.recommend([capture] * 5), "hold")
        self.assertEqual(
            cp.recommend([capture] * 5 + [{**capture, "qualified": False}]), "hold"
        )
        self.assertEqual(
            cp.recommend([{**capture, "host": capture["device"]}] * 6), "hold"
        )
        self.assertEqual(
            cp.recommend(
                [capture] * 5
                + [{**capture, "device": {"packing": 99}, "host": {"graph": 99}}]
            ),
            "hold",
        )

    def test_gap(self):
        self.data["device"].pop()
        result = cp.account(self.data, "a", 1)
        self.assertEqual(result["idle"], 50)
        self.assertTrue(result["qualified"])
        self.assertEqual(sum(result["host"].values()), 100)

    def test_nsight_export(self):
        import io
        import sqlite3
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path

        import chronos_evidence as ev

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            db = out / "trace.sqlite"
            with sqlite3.connect(db) as con:
                con.executescript("""
                    create table StringIds(id integer,value text);
                    insert into StringIds values (1,'cuLaunchKernel'),(2,'nuvec_row_sgemm');
                    create table NVTX_EVENTS(start,end,text,textId);
                    insert into NVTX_EVENTS values (100,200,'forecast-a',null),
                        (100,110,'prepare',null),(110,130,'graph',null),(130,200,'export',null);
                    create table CUPTI_ACTIVITY_KIND_RUNTIME(start,end,nameId,correlationId);
                    insert into CUPTI_ACTIVITY_KIND_RUNTIME values(140,145,1,7);
                    create table CUPTI_ACTIVITY_KIND_KERNEL(start,end,shortName,correlationId,deviceId,streamId);
                    insert into CUPTI_ACTIVITY_KIND_KERNEL values(150,185,2,7,0,1);
                """)
            con.close()
            before = {
                "active_bytes": 0,
                "peak_bytes": 0,
                "cached_bytes": 0,
                "system_allocations": 0,
                "kernel_launches": 0,
            }
            stats = out / "wheel-cuda.stats.json"
            ev.save(
                stats,
                {
                    "before": before,
                    "after": {**before, "kernel_launches": 1},
                    "iterations": 1,
                    "run_id": "a",
                },
            )
            ev.save(
                out / "wheel-cuda.process.json",
                {"run_id": "a", "iterations": 1, "stats_sha256": ev.file_digest(stats)},
            )
            with redirect_stdout(io.StringIO()):
                cp.normalize(db, out)
            data = ev.parse(ev.read(out / "timeline.json"))
            self.assertEqual(cp.account(data, "a", 1)["device"], {"projection": 35})
