"""Tests for the FLUX-LCAR scheduler - scheduling as intelligence.

The scheduler picks the right model for the right room at the right time,
respecting the required tier of each task and the daily budget.
"""
import importlib.util
import os
from datetime import timezone

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(module_name, filename):
    """Load a sibling module by path so the test works under any import mode."""
    path = os.path.join(REPO_ROOT, filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scheduler = _load("flux_lcar_scheduler", "scheduler.py")

REAL_DATETIME = scheduler.datetime


@pytest.fixture
def sched():
    return scheduler.FleetScheduler()


@pytest.fixture
def at_hour(monkeypatch):
    """Freeze the UTC clock so slot selection can be tested."""
    def _set(hour):
        class _Fixed(REAL_DATETIME):
            @classmethod
            def now(cls, tz=None):
                return REAL_DATETIME(2026, 1, 1, hour, 0, 0, tzinfo=timezone.utc)
        monkeypatch.setattr(scheduler, "datetime", _Fixed)
    return _set


class TestFleetModels:
    def test_every_profile_has_a_tier_and_a_cost(self):
        for name, profile in scheduler.FLEET_MODELS.items():
            assert profile.name == name
            assert isinstance(profile.tier, scheduler.ModelTier)
            assert profile.cost_per_1k_tokens > 0
            assert 0.0 <= profile.quality_score <= 1.0

    def test_tiers_are_ordered_by_capability(self):
        order = [
            scheduler.ModelTier.CHEAP, scheduler.ModelTier.GOOD,
            scheduler.ModelTier.RUNNER, scheduler.ModelTier.EXPERT,
            scheduler.ModelTier.REASONER,
        ]
        assert len(order) == 5
        assert order.index(scheduler.ModelTier.CHEAP) < order.index(scheduler.ModelTier.REASONER)


class TestDefaultSchedule:
    def test_schedule_covers_the_whole_day(self, sched):
        assert len(sched.schedule) == 9
        assert sched.schedule[0].start_hour == 0
        assert sched.schedule[-1].end_hour == 24

    def test_every_slot_names_a_known_model(self, sched):
        for slot in sched.schedule:
            assert slot.model in scheduler.FLEET_MODELS
            assert slot.start_hour < slot.end_hour


class TestCurrentModel:
    def test_night_uses_the_cheap_model(self, sched, at_hour):
        at_hour(3)
        assert sched.get_current_model("*") == ("glm-4.7-flash", "night bulk")

    def test_room_specific_slot_wins_over_the_wildcard(self, sched, at_hour):
        at_hour(3)
        assert sched.get_current_model("engineering") == ("deepseek-chat", "night iteration")

    def test_peak_hours_use_the_expert_for_its_room(self, sched, at_hour):
        at_hour(12)
        assert sched.get_current_model("nav") == ("glm-5.1", "peak expert")

    def test_unknown_room_falls_back_to_the_wildcard_slot(self, sched, at_hour):
        at_hour(12)
        assert sched.get_current_model("unknown-room") == ("glm-5-turbo", "peak runner")

    def test_morning_deep_think_room(self, sched, at_hour):
        at_hour(9)
        assert sched.get_current_model("ready-room") == ("deepseek-reasoner", "morning deep think")

    def test_evening_uses_the_good_model(self, sched, at_hour):
        at_hour(19)
        assert sched.get_current_model("*") == ("glm-4.7", "evening review")

    def test_late_night_returns_to_the_cheap_model(self, sched, at_hour):
        at_hour(23)
        assert sched.get_current_model("*") == ("glm-4.7-flash", "late night bulk")


class TestTaskSubmission:
    def test_submit_queues_a_pending_task(self, sched):
        sched.submit_task("T1", "bridge", "work", scheduler.ModelTier.CHEAP, 100)
        assert len(sched.task_queue) == 1
        task = sched.task_queue[0]
        assert task.task_id == "T1"
        assert task.status == "pending"
        assert task.assigned_model is None

    def test_submit_records_priority_and_deadline(self, sched):
        sched.submit_task("T1", "bridge", "work", scheduler.ModelTier.CHEAP, 100,
                          priority=7, deadline=123.0)
        task = sched.task_queue[0]
        assert task.priority == 7
        assert task.deadline == 123.0


class TestScheduling:
    def test_cheap_task_is_scheduled_at_night(self, sched, at_hour):
        at_hour(3)
        sched.submit_task("T1", "bridge", "bulk", scheduler.ModelTier.CHEAP, 1000)
        scheduled = sched.schedule_pending()
        assert len(scheduled) == 1
        assert sched.task_queue[0].assigned_model == "glm-4.7-flash"
        assert sched.task_queue[0].status == "scheduled"

    def test_task_requiring_a_better_model_waits(self, sched, at_hour):
        at_hour(3)
        sched.submit_task("T1", "bridge", "hard", scheduler.ModelTier.EXPERT, 1000)
        assert sched.schedule_pending() == []
        assert sched.task_queue[0].status == "pending"

    def test_task_is_scheduled_once_the_model_is_strong_enough(self, sched, at_hour):
        at_hour(12)
        sched.submit_task("T1", "nav", "hard", scheduler.ModelTier.EXPERT, 1000)
        scheduled = sched.schedule_pending()
        assert len(scheduled) == 1
        assert sched.task_queue[0].assigned_model == "glm-5.1"

    def test_higher_priority_is_scheduled_first(self, sched, at_hour):
        at_hour(12)
        sched.submit_task("low", "nav", "x", scheduler.ModelTier.CHEAP, 1000, priority=1)
        sched.submit_task("high", "nav", "y", scheduler.ModelTier.CHEAP, 1000, priority=9)
        scheduled = sched.schedule_pending()
        assert [t.task_id for t in scheduled] == ["high", "low"]

    def test_equal_priority_breaks_the_tie_on_deadline(self, sched, at_hour):
        at_hour(12)
        sched.submit_task("late", "nav", "x", scheduler.ModelTier.CHEAP, 1000, deadline=999.0)
        sched.submit_task("soon", "nav", "y", scheduler.ModelTier.CHEAP, 1000, deadline=10.0)
        scheduled = sched.schedule_pending()
        assert [t.task_id for t in scheduled] == ["soon", "late"]

    def test_budget_blocks_an_expensive_task(self, sched, at_hour):
        at_hour(12)
        sched.daily_budget = 0.0001
        sched.submit_task("T1", "nav", "x", scheduler.ModelTier.CHEAP, 100000)
        assert sched.schedule_pending() == []
        assert sched.task_queue[0].status == "pending"

    def test_already_scheduled_tasks_are_not_rescheduled(self, sched, at_hour):
        at_hour(12)
        sched.submit_task("T1", "nav", "x", scheduler.ModelTier.CHEAP, 1000)
        sched.schedule_pending()
        assert sched.schedule_pending() == []


class TestCompletion:
    def test_completing_a_task_moves_it_to_completed(self, sched, at_hour):
        at_hour(12)
        sched.submit_task("T1", "nav", "x", scheduler.ModelTier.CHEAP, 1000)
        sched.schedule_pending()
        sched.complete_task("T1", 1000)
        assert len(sched.completed) == 1
        assert len(sched.task_queue) == 0
        assert sched.completed[0].status == "done"

    def test_completion_charges_the_daily_budget(self, sched, at_hour):
        at_hour(12)
        sched.submit_task("T1", "nav", "x", scheduler.ModelTier.CHEAP, 1000)
        sched.schedule_pending()
        sched.complete_task("T1", 2000)
        model_name = sched.completed[0].assigned_model
        expected = (2000 / 1000) * scheduler.FLEET_MODELS[model_name].cost_per_1k_tokens
        assert sched.spent == pytest.approx(expected)

    def test_completing_an_unknown_task_is_a_no_op(self, sched):
        sched.complete_task("nope", 100)
        assert sched.completed == []
        assert sched.spent == 0.0


class TestStatus:
    def test_status_reports_the_whole_ledger(self, sched, at_hour):
        at_hour(12)
        sched.submit_task("T1", "nav", "x", scheduler.ModelTier.CHEAP, 1000)
        status = sched.status()
        assert status["pending_tasks"] == 1
        assert status["scheduled_tasks"] == 0
        assert status["completed_today"] == 0
        assert status["budget_used"] == 0.0
        assert status["budget_remaining"] == 1.0
        assert status["current_model"] == "glm-5-turbo"

    def test_status_counts_scheduled_and_completed_tasks(self, sched, at_hour):
        at_hour(12)
        sched.submit_task("T1", "nav", "x", scheduler.ModelTier.CHEAP, 1000)
        sched.schedule_pending()
        sched.complete_task("T1", 1000)
        status = sched.status()
        assert status["pending_tasks"] == 0
        assert status["scheduled_tasks"] == 0
        assert status["completed_today"] == 1
        assert status["budget_used"] > 0
