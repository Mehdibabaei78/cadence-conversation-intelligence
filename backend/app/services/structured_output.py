"""Stage 3: Structured Output & Meeting Intelligence (Local LLM, Cloud API, and Extractive NLP)."""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from typing import Any, Optional

logger = logging.getLogger(__name__)

from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import settings
from app.schemas.intelligence import (
    ActionItem,
    DecisionItem,
    MeetingIntelligence,
    OpenQuestion,
    SpeakerInsight,
    TopicChapter,
)
from app.schemas.meeting import SegmentDTO, SpeakerStat
from app.services.model_manager import model_manager

ACTION_PATTERNS = re.compile(
    r"\b(will|should|need to|needs to|going to|gonna|let's|lets|have to|must|action item|"
    r"follow up|prepare|send|create|update|check|review|design|build|test|schedule)\b|"
    r"(باید|حتماً|آماده کن|ارسال کن|بررسی کن|پیگیری|انجام بد|تست کن|بفرست|تنظیم کن|بنویس)",
    re.IGNORECASE,
)
DECISION_PATTERNS = re.compile(
    r"\b(decided|agreed|agree|consensus|let's go with|we'll use|we will use|settled on|"
    r"approved|confirmed|chosen|choice is|finalized|conclusion)\b|"
    r"(تصمیم گرفتیم|موافقم|توافق شد|تایید شد|قطعی شد|جمع‌بندی|انتخاب کنیم|همین رو ببریم)",
    re.IGNORECASE,
)
PERSIAN_STOP_WORDS = {
    "است", "هست", "بود", "شد", "شود", "می", "های", "برای", "این", "آن", "که", "از", "به", "در", "با", "را", "و", "یا",
    "اما", "ولی", "اگر", "تا", "هم", "من", "تو", "ما", "شما", "او", "آنها", "خود", "یک", "دو", "همه", "خیلی", "بله", "خوب", "سلام",
}
STOP_PHRASES = {
    "yeah", "yes", "no", "okay", "ok", "right", "um", "uh", "hmm", "mm-hmm", "uh-huh", "sure", "well", "actually",
} | PERSIAN_STOP_WORDS


def _is_persian(text: str) -> bool:
    fa_chars = len(re.findall(r"[\u0600-\u06FF]", text))
    return fa_chars >= max(8, len(text) * 0.12)


def _format_transcript_for_prompt(segments: list[SegmentDTO], max_chars: int = 12000) -> str:
    lines: list[str] = []
    total = 0
    for seg in segments:
        line = f"[{seg.start_time:.1f}s - {seg.end_time:.1f}s] {seg.speaker_name}: {seg.text}"
        if total + len(line) > max_chars:
            lines.append("... [transcript truncated for context window] ...")
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


def _infer_meeting_type(text_all: str) -> str:
    low = text_all.lower()
    if any(k in low for k in ("prototype", "remote control", "design", "interface", "button", "casing", "lcd", "طراحی", "رابط کاربری", "نسخه")):
        return "design_review"
    if any(k in low for k in ("sprint", "yesterday", "today", "blocker", "standup", "اسپرینت", "دیروز", "امروز")):
        return "standup"
    if any(k in low for k in ("roadmap", "quarter", "budget", "schedule", "milestone", "deadline", "برنامه", "زمان‌بندی", "بودجه", "فاز")):
        return "planning"
    if any(k in low for k in ("idea", "brainstorm", "what if", "concept", "option", "ایده", "پیشنهاد")):
        return "brainstorm"
    if any(k in low for k in ("decide", "approve", "vote", "choose", "agreed", "تصمیم", "توافق", "تایید")):
        return "decision"
    return "general"


def _infer_sentiment(text_all: str) -> str:
    low = text_all.lower()
    pos = sum(low.count(w) for w in ("great", "good", "agree", "nice", "excellent", "works", "love", "happy", "عالی", "خوب", "موافق", "مفید"))
    neg = sum(low.count(w) for w in ("problem", "issue", "concern", "difficult", "bad", "wrong", "fail", "disagree", "مشکل", "خطا", "نگرانی", "کند"))
    if pos >= neg + 2:
        return "positive"
    if neg > pos + 2:
        return "tense"
    if pos > 0 and neg > 0:
        return "mixed"
    return "neutral"


def _extract_keywords(texts: list[str], top_k: int = 10) -> list[str]:
    cleaned = [t for t in texts if len(t.split()) >= 3]
    joined = " ".join(cleaned)
    persian = _is_persian(joined)
    if not cleaned:
        return ["گفتگو", "جلسه"] if persian else ["meeting", "discussion"]
    try:
        stop_arg = list(PERSIAN_STOP_WORDS) if persian else "english"
        vec = TfidfVectorizer(stop_words=stop_arg, ngram_range=(1, 2), max_features=40)
        mat = vec.fit_transform(cleaned)
        scores = mat.sum(axis=0).A1
        terms = vec.get_feature_names_out()
        ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)
        out: list[str] = []
        for term, _ in ranked:
            if term in STOP_PHRASES or len(term) < 3:
                continue
            if not any(term in existing for existing in out):
                out.append(term)
            if len(out) >= top_k:
                break
        return out or (["گفتگو", "جلسه"] if persian else ["meeting", "discussion"])
    except Exception:
        words = Counter(
            w.lower().strip(".,?!؟'\"")
            for t in cleaned
            for w in t.split()
            if len(w) > 3 and w.lower() not in STOP_PHRASES
        )
        return [w for w, _ in words.most_common(top_k)] or (["جلسه"] if persian else ["meeting"])


def _extractive_intelligence(
    segments: list[SegmentDTO],
    speaker_stats: list[SpeakerStat],
    title: str,
) -> MeetingIntelligence:
    """Fast, deterministic NLP analyzer producing schema-valid MeetingIntelligence."""
    if not segments:
        return MeetingIntelligence(
            executive_summary=f"No spoken segments were detected in '{title}'.",
            meeting_type="general",
            sentiment_overall="neutral",
            keywords=["silence"],
            topics=[],
            decisions=[],
            action_items=[],
            open_questions=[],
            key_entities=[],
            speaker_profiles=[],
            briefing_script=f"Meeting '{title}' contained no detectable speech segments.",
        )

    texts = [s.text for s in segments]
    full_text = " ".join(texts)
    persian = _is_persian(full_text)
    keywords = _extract_keywords(texts, top_k=10)
    meeting_type = _infer_meeting_type(full_text)
    sentiment = _infer_sentiment(full_text)

    # TF-IDF sentence importance scoring for summary
    substantive = [s for s in segments if len(s.text.split()) >= 5] or segments
    try:
        vec = TfidfVectorizer(stop_words=list(PERSIAN_STOP_WORDS) if persian else "english")
        mat = vec.fit_transform([s.text for s in substantive])
        scores = mat.sum(axis=1).A1
        ranked_idx = sorted(range(len(substantive)), key=lambda i: scores[i], reverse=True)[:4]
        ranked_idx.sort()
        summary_sents = [
            f"{substantive[i].speaker_name}: «{substantive[i].text}»"
            if persian
            else f"{substantive[i].speaker_name} noted: \"{substantive[i].text}\""
            for i in ranked_idx
        ]
    except Exception:
        summary_sents = [s.text for s in substantive[:3]]

    speaker_count = len(speaker_stats) or len({s.speaker_id for s in segments})
    duration = max(s.end_time for s in segments)
    if persian:
        exec_summary = (
            f"این جلسه ({title}) به مدت {duration:.0f} ثانیه با حضور {speaker_count} گوینده برگزار شد و "
            f"محورهای اصلی آن {', '.join(keywords[:4])} بود. "
            + " ".join(summary_sents[:2])
        )
    else:
        exec_summary = (
            f"This {meeting_type.replace('_', ' ')} session ({title}) spanned {duration:.0f} seconds "
            f"with {speaker_count} active participant(s), focusing on {', '.join(keywords[:4])}. "
            + " ".join(summary_sents[:2])
        )

    # Topic chapters by temporal grouping (up to 4 chapters)
    n_chapters = min(4, max(1, len(segments) // 4))
    chunk_size = max(1, (len(segments) + n_chapters - 1) // n_chapters)
    topics: list[TopicChapter] = []
    for c_idx in range(0, len(segments), chunk_size):
        grp = segments[c_idx : c_idx + chunk_size]
        grp_kw = _extract_keywords([g.text for g in grp], top_k=3)
        chap_title = (
            " و ".join(grp_kw[:2]) if persian else " & ".join(k.title() for k in grp_kw[:2])
        ) or (f"بخش {len(topics) + 1}" if persian else f"Discussion Part {len(topics) + 1}")
        key_pts = [g.text for g in sorted(grp, key=lambda x: len(x.text), reverse=True)[:2]]
        topics.append(
            TopicChapter(
                title=chap_title[:120],
                start_time=grp[0].start_time,
                end_time=grp[-1].end_time,
                summary=(
                    f"گویندگان ({', '.join(sorted({g.speaker_name for g in grp}))}) درباره {', '.join(grp_kw)} گفتگو کردند."
                    if persian
                    else f"Participants ({', '.join(sorted({g.speaker_name for g in grp}))}) discussed {', '.join(grp_kw)}."
                ),
                key_points=key_pts,
            )
        )

    # Action items, decisions, and open questions
    action_items: list[ActionItem] = []
    decisions: list[DecisionItem] = []
    open_questions: list[OpenQuestion] = []

    for seg in segments:
        txt = seg.text.strip()
        if len(txt.split()) < 4:
            continue
        if ("?" in txt or "؟" in txt) and len(open_questions) < 6:
            open_questions.append(
                OpenQuestion(
                    question=txt,
                    raised_by=seg.speaker_name,
                    timestamp=seg.start_time,
                    status="open",
                )
            )
        if DECISION_PATTERNS.search(txt) and len(decisions) < 6:
            decisions.append(
                DecisionItem(
                    decision=txt,
                    owner=seg.speaker_name,
                    timestamp=seg.start_time,
                    confidence=0.78,
                )
            )
        if ACTION_PATTERNS.search(txt) and len(action_items) < 8:
            low = txt.lower()
            prio = (
                "high"
                if any(k in low for k in ("must", "urgent", "critical", "immediately", "حتماً", "فوری", "سریع"))
                else "medium"
            )
            action_items.append(
                ActionItem(
                    task=txt,
                    assignee=seg.speaker_name,
                    priority=prio,  # type: ignore[arg-type]
                    due_hint="جلسه بعدی" if persian else "Next sync",
                    timestamp=seg.start_time,
                    evidence_quote=txt[:180],
                )
            )

    if not action_items and substantive:
        top_seg = max(substantive, key=lambda s: len(s.text.split()))
        action_items.append(
            ActionItem(
                task=f"Follow up on key discussion points regarding {keywords[0] if keywords else 'next steps'}.",
                assignee=top_seg.speaker_name,
                priority="medium",
                due_hint="Next meeting",
                timestamp=top_seg.start_time,
                evidence_quote=top_seg.text[:180],
            )
        )

    # Entities (capitalized multi-char terms excluding start-of-sentence noise)
    entities = sorted(
        {
            m.group(0)
            for t in texts
            for m in re.finditer(r"\b[A-Z][a-zA-Z0-9]{2,}\b", t)
            if m.group(0).lower() not in STOP_PHRASES
        }
    )[:12]

    # Speaker profiles
    speaker_profiles: list[SpeakerInsight] = []
    for st in speaker_stats:
        spk_segs = [s for s in segments if s.speaker_id == st.speaker_id]
        q_count = sum(1 for s in spk_segs if "?" in s.text)
        if st.talk_ratio_pct >= 38:
            role = "Primary Lead / Presenter"
        elif q_count >= 2:
            role = "Facilitator / Reviewer"
        else:
            role = "Contributor"
        style = "Inquisitive & analytical" if q_count >= 2 else ("Concise" if st.avg_turn_sec < 4 else "Detailed & narrative")
        contribs = [s.text for s in sorted(spk_segs, key=lambda x: len(x.text), reverse=True)[:2]]
        speaker_profiles.append(
            SpeakerInsight(
                speaker_id=st.speaker_name,
                inferred_role=role,
                talk_ratio_pct=st.talk_ratio_pct,
                communication_style=style,
                key_contributions=contribs,
            )
        )

    briefing_parts = [
        f"Here is the executive briefing for {title}.",
        exec_summary,
    ]
    if decisions:
        briefing_parts.append(f"Key decision captured: {decisions[0].decision}")
    if action_items:
        briefing_parts.append(
            f"There are {len(action_items)} action items identified, starting with {action_items[0].assignee}: {action_items[0].task}"
        )
    if open_questions:
        briefing_parts.append(f"One open question raised by {open_questions[0].raised_by}: {open_questions[0].question}")

    return MeetingIntelligence(
        executive_summary=exec_summary,
        meeting_type=meeting_type,  # type: ignore[arg-type]
        sentiment_overall=sentiment,  # type: ignore[arg-type]
        keywords=keywords,
        topics=topics,
        decisions=decisions,
        action_items=action_items,
        open_questions=open_questions,
        key_entities=entities,
        speaker_profiles=speaker_profiles,
        briefing_script=" ".join(briefing_parts),
    )


def _extract_json_block(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError("LLM response did not contain a valid JSON object.")
        return json.loads(match.group(0))


def _build_llm_prompt(transcript_text: str, title: str, speaker_stats: list[SpeakerStat]) -> str:
    schema_hint = json.dumps(MeetingIntelligence.model_json_schema(), indent=2)
    stats_text = ", ".join(f"{s.speaker_name} ({s.talk_ratio_pct}%)" for s in speaker_stats)
    return (
        "You are an expert Conversation Intelligence engine. Analyze the meeting transcript below and "
        "return ONLY a valid JSON object strictly matching the JSON Schema.\n"
        f"Meeting Title: {title}\n"
        f"Speakers & Talk Ratios: {stats_text}\n\n"
        f"JSON Schema:\n{schema_hint}\n\n"
        f"Transcript:\n{transcript_text}\n\n"
        "Return ONLY raw JSON without markdown fences."
    )


def _openai_compatible_intelligence(
    segments: list[SegmentDTO],
    speaker_stats: list[SpeakerStat],
    title: str,
    api_key: str,
    base_url: str,
    model_name: str,
) -> MeetingIntelligence:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=90.0)
    transcript_text = _format_transcript_for_prompt(segments)
    prompt = _build_llm_prompt(transcript_text, title, speaker_stats)

    last_err: Optional[Exception] = None
    messages = [
        {"role": "system", "content": "Output strictly valid JSON matching the requested schema."},
        {"role": "user", "content": prompt},
    ]
    use_json_mode = True
    for _ in range(3):
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.1,
        }
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            err_msg = str(exc).lower()
            if use_json_mode and ("response_format" in err_msg or "400" in err_msg or "422" in err_msg):
                use_json_mode = False
                last_err = exc
                continue
            raise
        content = resp.choices[0].message.content or ""
        try:
            data = _extract_json_block(content)
            return MeetingIntelligence.model_validate(data)
        except Exception as exc:
            last_err = exc
            messages.append({"role": "assistant", "content": content})
            messages.append(
                {"role": "user", "content": f"Validation error: {exc}. Return corrected JSON only."}
            )
    raise RuntimeError(f"OpenAI-compatible structured output failed: {last_err}")


def _local_llm_intelligence(
    segments: list[SegmentDTO],
    speaker_stats: list[SpeakerStat],
    title: str,
    model_name: str,
) -> MeetingIntelligence:
    import torch

    tokenizer, model = model_manager.get_local_llm(model_name)
    try:
        transcript_text = _format_transcript_for_prompt(segments, max_chars=6500)
        prompt = _build_llm_prompt(transcript_text, title, speaker_stats)
        messages = [
            {"role": "system", "content": "You output strictly valid JSON conforming to the provided schema."},
            {"role": "user", "content": prompt},
        ]
        text_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text_input], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=1400,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
        data = _extract_json_block(raw)
        return MeetingIntelligence.model_validate(data)
    finally:
        model_manager.unload_llm()


def extract_meeting_intelligence(
    segments: list[SegmentDTO],
    speaker_stats: list[SpeakerStat],
    title: str,
    provider: str = "auto",
) -> tuple[MeetingIntelligence, str, str, float]:
    """
    Run Stage 3 Structured Output and return:
    (MeetingIntelligence, provider_used, model_used, elapsed_sec).
    """
    t0 = time.perf_counter()
    prefs = settings.load_runtime_preferences()
    chosen = provider if provider != "auto" else prefs.llm_provider

    if chosen == "auto":
        if prefs.openai_api_key:
            chosen = "openai_compatible"
        else:
            chosen = "extractive"

    if chosen == "openai_compatible":
        if not prefs.openai_api_key:
            intel = _extractive_intelligence(segments, speaker_stats, title)
            return intel, "extractive", "cadence-nlp-v1", round(time.perf_counter() - t0, 3)
        try:
            intel = _openai_compatible_intelligence(
                segments,
                speaker_stats,
                title,
                api_key=prefs.openai_api_key,
                base_url=prefs.openai_base_url,
                model_name=prefs.openai_model,
            )
            return intel, "openai_compatible", prefs.openai_model, round(time.perf_counter() - t0, 3)
        except Exception as exc:
            logger.warning("OpenAI-compatible LLM failed (%s); falling back to extractive NLP.", exc)
            intel = _extractive_intelligence(segments, speaker_stats, title)
            return intel, "extractive_fallback", "cadence-nlp-v1", round(time.perf_counter() - t0, 3)

    if chosen == "local_llm":
        try:
            intel = _local_llm_intelligence(
                segments,
                speaker_stats,
                title,
                model_name=prefs.local_llm_model,
            )
            return intel, "local_llm", prefs.local_llm_model, round(time.perf_counter() - t0, 3)
        except Exception as exc:
            logger.warning("OpenAI-compatible LLM failed (%s); falling back to extractive NLP.", exc)
            intel = _extractive_intelligence(segments, speaker_stats, title)
            return intel, "extractive_fallback", "cadence-nlp-v1", round(time.perf_counter() - t0, 3)

    intel = _extractive_intelligence(segments, speaker_stats, title)
    return intel, "extractive", "cadence-nlp-v1", round(time.perf_counter() - t0, 3)
