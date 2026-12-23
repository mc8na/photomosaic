import unittest

from benchmark_capacity import wait_job


class BenchmarkHarnessTests(unittest.TestCase):
    def test_wait_job_requests_and_reports_cancellation(self):
        class Backend:
            def __init__(self):
                self.cancelled = False

            def get_session(self, token):
                return "session", object()

            def status(self, session, job_id):
                return {"status": "cancelled" if self.cancelled else "running"}

            def cancel(self, session, job_id):
                self.cancelled = True
                return {"status": "cancelled", "cancelled": True}

        backend = Backend()
        result = wait_job(backend, "session", "token", "job", 1,
                          cancel_after_seconds=0)
        self.assertEqual(result["status"], "cancelled")
        self.assertTrue(result["cancellation_requested"])


if __name__ == "__main__":
    unittest.main()
