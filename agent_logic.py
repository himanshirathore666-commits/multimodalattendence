"""
Rule-based AI agent for multimodal classroom engagement interpretation.

Evaluates `visual_engagement_score` and `audio_participation_score` (0–100 each)
using deterministic `if-elif-else` rules to produce:
1. A clear session engagement status
2. A concise insight message summarizing multimodal behavior
3. 2–3 practical suggestions for improving class interaction
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import NamedTuple, Optional


class AgentFeedback(NamedTuple):
    """Primary return value: `(status, insight, suggestions)`."""

    status: str
    insight: str
    suggestions: list[str]


@dataclass(frozen=True)
class SessionAssessment:
    """Detailed rule-based session assessment including normalized input levels."""

    status: str
    insight: str
    suggestions: list[str]
    visual_engagement_score: float
    audio_participation_score: float
    combined_score: float
    visual_level: str
    audio_level: str


def _clamp_score(value: Optional[float], name: str) -> float:
    """Convert an optional score to a finite float clamped within [0.0, 100.0]."""
    if value is None:
        return 0.0
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric value between 0 and 100.") from exc

    if math.isnan(numeric) or math.isinf(numeric):
        return 0.0
    return round(max(0.0, min(100.0, numeric)), 2)


def _categorize_level(score: float, high_threshold: float = 70.0, moderate_threshold: float = 40.0) -> str:
    """Map a 0–100 score to `'High'`, `'Moderate'`, or `'Low'`."""
    if score >= high_threshold:
        return "High"
    elif score >= moderate_threshold:
        return "Moderate"
    else:
        return "Low"


class EngagementAgent:
    """
    Rule-based AI agent that synthesizes visual engagement and audio participation
    scores into actionable classroom feedback.
    """

    def __init__(
        self,
        high_threshold: float = 70.0,
        moderate_threshold: float = 40.0,
        visual_weight: float = 0.55,
        audio_weight: float = 0.45,
    ) -> None:
        self.high_threshold = high_threshold
        self.moderate_threshold = moderate_threshold
        self.visual_weight = visual_weight
        self.audio_weight = audio_weight

    def assess_detailed(
        self,
        visual_engagement_score: Optional[float],
        audio_participation_score: Optional[float],
    ) -> SessionAssessment:
        """
        Evaluate visual and audio scores with `if-elif-else` rules and return a
        complete `SessionAssessment`.
        """
        visual = _clamp_score(visual_engagement_score, "visual_engagement_score")
        audio = _clamp_score(audio_participation_score, "audio_participation_score")

        visual_level = _categorize_level(
            visual,
            high_threshold=self.high_threshold,
            moderate_threshold=self.moderate_threshold,
        )
        audio_level = _categorize_level(
            audio,
            high_threshold=self.high_threshold,
            moderate_threshold=self.moderate_threshold,
        )
        combined = round(
            self.visual_weight * visual + self.audio_weight * audio,
            2,
        )

        # Rule-based decision tree combining visual attention and vocal participation.
        if visual == 0.0 and audio == 0.0:
            status = "Inactive / No Engagement Detected"
            insight = (
                "No visual attention (0.0/100) or audio participation (0.0/100) was detected; "
                "the session may be paused, muted, or empty."
            )
            suggestions = [
                "Verify that both the classroom camera and microphone inputs are active and unobstructed.",
                "Start the session with a quick verbal check-in or poll to confirm student presence.",
            ]
        elif visual >= self.high_threshold and audio >= self.high_threshold:
            status = "Highly Engaged"
            insight = (
                f"Students show strong visual focus ({visual:.1f}/100) alongside active vocal "
                f"participation ({audio:.1f}/100), indicating an attentive and interactive class."
            )
            suggestions = [
                "Maintain momentum by rotating open-ended follow-up questions across quieter students.",
                "Capture key takeaways from the discussion on screen to reinforce collaborative learning.",
                "Introduce a brief synthesis activity or peer challenge to sustain high energy.",
            ]
        elif visual >= self.high_threshold and audio >= self.moderate_threshold:
            status = "Attentive & Moderately Interactive"
            insight = (
                f"Visual attention is strong ({visual:.1f}/100) with steady but moderate verbal "
                f"participation ({audio:.1f}/100); students are following along well."
            )
            suggestions = [
                "Use targeted cold-calling or small think-pair-share prompts to draw more voices into the discussion.",
                "Pause after major concepts and ask students to summarize the idea in their own words.",
                "Offer a quick chat or hand-raise prompt for students hesitant to unmute.",
            ]
        elif visual >= self.high_threshold and audio < self.moderate_threshold:
            status = "Attentive but Quiet (Passive Listening)"
            insight = (
                f"Visual engagement is high ({visual:.1f}/100) while audio participation is low "
                f"({audio:.1f}/100), suggesting attentive but mostly one-way passive listening."
            )
            suggestions = [
                "Break up lecture segments every 5–10 minutes with a direct comprehension question.",
                "Run a 60-second pair discussion or rapid-fire poll to lower the barrier to speaking up.",
                "Ask open-ended 'why' or 'how' questions instead of yes/no checks.",
            ]
        elif visual >= self.moderate_threshold and audio >= self.high_threshold:
            status = "Vocally Active with Mixed Visual Focus"
            insight = (
                f"Audio participation is high ({audio:.1f}/100) while visual focus is moderate "
                f"({visual:.1f}/100), which often happens when students converse while taking notes or looking away."
            )
            suggestions = [
                "Direct attention back to shared visuals or slides when summarizing key points.",
                "Check whether off-screen distractions are pulling gaze away during group discussion.",
                "Use visual cues or on-screen prompts to anchor attention during Q&A.",
            ]
        elif visual >= self.moderate_threshold and audio >= self.moderate_threshold:
            status = "Moderately Engaged"
            insight = (
                f"Both visual focus ({visual:.1f}/100) and audio participation ({audio:.1f}/100) are at "
                "moderate levels, showing baseline involvement with room to boost energy."
            )
            suggestions = [
                "Introduce an interactive problem, live demo, or real-world example to spark curiosity.",
                "Invite students to debate two possible approaches before revealing the answer.",
                "Change pacing with a short guided exercise to re-center focus.",
            ]
        elif visual >= self.moderate_threshold and audio < self.moderate_threshold:
            status = "Partially Attentive & Low Interaction"
            insight = (
                f"Visual engagement is moderate ({visual:.1f}/100) and audio participation is low "
                f"({audio:.1f}/100), indicating waning focus and minimal verbal involvement."
            )
            suggestions = [
                "Switch from continuous explanation to an interactive Q&A or guided walkthrough.",
                "Call on small groups or volunteers to walk through the next step aloud.",
                "Check if the current pace or material difficulty is causing hesitation.",
            ]
        elif visual < self.moderate_threshold and audio >= self.high_threshold:
            status = "Low Visual Focus Despite High Audio"
            insight = (
                f"Audio activity is high ({audio:.1f}/100), but visual orientation toward the session "
                f"is low ({visual:.1f}/100), suggesting side conversations, multitasking, or off-camera audio."
            )
            suggestions = [
                "Re-align the class with a clear visual focal point (shared whiteboard, slide, or prompt).",
                "Structure discussion into focused turns so students engage both visually and verbally.",
                "Verify camera framing so seated students remain clearly visible during group talk.",
            ]
        elif visual < self.moderate_threshold and audio >= self.moderate_threshold:
            status = "Low Visual Focus with Partial Audio"
            insight = (
                f"Visual attention is low ({visual:.1f}/100) with moderate audio activity "
                f"({audio:.1f}/100), pointing to fragmented attention across the classroom."
            )
            suggestions = [
                "Pause for a brief attention reset and clearly restate the session's current objective.",
                "Use a structured interactive task (e.g., quick quiz or group prompt) to bring eyes and voices back.",
                "Ask a concrete visual question tied directly to what is currently shown on screen.",
            ]
        else:
            status = "Low Engagement (Disengaged)"
            insight = (
                f"Both visual engagement ({visual:.1f}/100) and audio participation ({audio:.1f}/100) "
                "are low, indicating significant disengagement or fatigue."
            )
            suggestions = [
                "Take a brief 1–2 minute reset or stretch break before transitioning to a new activity.",
                "Shift immediately to a hands-on exercise, poll, or small-group breakout discussion.",
                "Check in directly with students about pacing, clarity, or technical/audio issues.",
            ]

        return SessionAssessment(
            status=status,
            insight=insight,
            suggestions=suggestions,
            visual_engagement_score=visual,
            audio_participation_score=audio,
            combined_score=combined,
            visual_level=visual_level,
            audio_level=audio_level,
        )

    def evaluate(
        self,
        visual_engagement_score: Optional[float],
        audio_participation_score: Optional[float],
    ) -> AgentFeedback:
        """
        Evaluate scores and return `AgentFeedback(status, insight, suggestions)`.
        """
        assessment = self.assess_detailed(visual_engagement_score, audio_participation_score)
        return AgentFeedback(
            status=assessment.status,
            insight=assessment.insight,
            suggestions=assessment.suggestions,
        )


def evaluate_session_engagement(
    visual_engagement_score: Optional[float],
    audio_participation_score: Optional[float],
) -> AgentFeedback:
    """
    Convenience function returning `(status, insight, suggestions)` for a session.
    """
    return EngagementAgent().evaluate(visual_engagement_score, audio_participation_score)


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate classroom engagement from visual and audio scores."
    )
    parser.add_argument(
        "--visual",
        type=float,
        required=True,
        help="Visual engagement score (0-100).",
    )
    parser.add_argument(
        "--audio",
        type=float,
        required=True,
        help="Audio participation score (0-100).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_cli_args()
    assessment = EngagementAgent().assess_detailed(args.visual, args.audio)
    print(f"Status: {assessment.status}")
    print(f"Combined Score: {assessment.combined_score:.2f} / 100")
    print(f"Insight: {assessment.insight}")
    print("Suggestions:")
    for idx, suggestion in enumerate(assessment.suggestions, start=1):
        print(f"  {idx}. {suggestion}")
