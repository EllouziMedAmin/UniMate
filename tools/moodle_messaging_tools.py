"""Moodle messaging & forum tools: read messages/discussions, send messages, reply in forums.

Reading never marks anything as read on Moodle. Sending is CONFIRM-gated, and while
``UNIMATE_MOODLE_SEND_SELF_ONLY`` is on (the default) messages may only go to the user's own
private self-conversation and forum replies are refused, so nobody else is disturbed.
"""

from __future__ import annotations

from typing import Any, Optional

from core.moodle import MoodleService
from core.tools import RiskTier, ToolResult, ToolSpec

SELF_ONLY_MSG = (
    "Blocked by safety switch UNIMATE_MOODLE_SEND_SELF_ONLY: Moodle messages may only be sent to the "
    "user's own private self-conversation (to_self=true). Tell the user it was not sent."
)
FORUM_BLOCKED_MSG = (
    "Blocked by safety switch UNIMATE_MOODLE_SEND_SELF_ONLY: forum replies are disabled because everyone "
    "in the course would see them. Offer to draft the reply text for the user instead."
)


def build_moodle_messaging_tools(moodle: MoodleService, *, send_self_only: bool = True) -> list[ToolSpec]:
    """Return 4 Moodle messaging/forum tools (2 READ, 2 CONFIRM)."""

    def _resolve_target(args: dict[str, Any]) -> str:
        if args.get("to_self"):
            return str(moodle.get_self_conversation_id())
        cid = str(args.get("conversation_id") or "").strip()
        if not cid:
            raise ValueError("Give either to_self=true or a conversation_id from moodle_list_messages.")
        return cid

    # -- READ ------------------------------------------------------------------
    def _list_messages(args: dict[str, Any]) -> ToolResult:
        limit = int(args.get("limit", 15))
        cid = str(args.get("conversation_id") or "").strip()
        try:
            if cid:
                res = moodle.get_conversation_messages(cid, limit=limit)
                return ToolResult(
                    ok=True,
                    summary=f"Read {len(res['messages'])} message(s) from conversation {cid}.",
                    data=res,
                )
            convs = moodle.list_conversations(limit=limit)
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Could not read Moodle messages: {exc}", error=str(exc))
        unread = sum(c["unread_count"] for c in convs)
        return ToolResult(
            ok=True,
            summary=f"Found {len(convs)} Moodle conversation(s), {unread} unread message(s).",
            data={"conversations": convs},
        )

    def _get_discussion_posts(args: dict[str, Any]) -> ToolResult:
        did = str(args.get("discussion_id") or "").strip()
        course = str(args.get("course_code") or "").strip()
        try:
            if did:
                posts = moodle.get_discussion_posts(did, limit=int(args.get("limit", 30)))
                return ToolResult(
                    ok=True,
                    summary=f"Read {len(posts)} post(s) in discussion {did}.",
                    data={"discussion_id": did, "posts": posts},
                )
            if not course:
                return ToolResult(
                    ok=False,
                    summary="Give a course_code to list discussions, or a discussion_id to read its posts.",
                    error="missing course_code or discussion_id",
                )
            rows = moodle.list_forum_discussions(
                course, limit=int(args.get("limit", 10)), query=str(args.get("query") or "")
            )
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Could not read Moodle forum: {exc}", error=str(exc))
        return ToolResult(
            ok=True,
            summary=f"Found {len(rows)} forum discussion(s) in '{course}'.",
            data={"course": course, "discussions": rows},
        )

    # -- CONFIRM: send message -------------------------------------------------
    def _send_precheck(args: dict[str, Any]) -> Optional[str]:
        if not str(args.get("text") or "").strip():
            return "Message text is empty."
        if not send_self_only or args.get("to_self"):
            return None
        cid = str(args.get("conversation_id") or "").strip()
        if cid and cid == str(moodle.get_self_conversation_id()):
            return None
        return SELF_ONLY_MSG

    def _send_message(args: dict[str, Any]) -> ToolResult:
        reason = _send_precheck(args)  # re-check at execution time (switch may have changed)
        if reason:
            return ToolResult(ok=False, summary=reason, error=reason)
        try:
            cid = _resolve_target(args)
            res = moodle.send_to_conversation(cid, str(args["text"]))
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Moodle message was not sent: {exc}", error=str(exc))
        who = "yourself (private notes)" if args.get("to_self") else (args.get("recipient_name") or f"conversation {cid}")
        return ToolResult(ok=True, summary=f"Sent Moodle message to {who}.", data=res)

    def _send_preview(args: dict[str, Any]) -> tuple[str, str, str]:
        if args.get("to_self"):
            who = "Yourself (private self-conversation)"
        else:
            who = args.get("recipient_name") or f"Conversation #{args.get('conversation_id', '?')}"
        text = str(args.get("text") or "")
        return f"Send Moodle message to {who}", text[:400], "Send"

    # -- CONFIRM: forum reply --------------------------------------------------
    def _reply_precheck(args: dict[str, Any]) -> Optional[str]:
        if not str(args.get("message") or "").strip():
            return "Reply message is empty."
        return FORUM_BLOCKED_MSG if send_self_only else None

    def _reply_forum(args: dict[str, Any]) -> ToolResult:
        reason = _reply_precheck(args)
        if reason:
            return ToolResult(ok=False, summary=reason, error=reason)
        try:
            res = moodle.reply_to_forum_post(
                str(args["post_id"]),
                subject=str(args.get("subject") or "Re:"),
                message=str(args["message"]),
            )
        except Exception as exc:
            return ToolResult(ok=False, summary=f"Forum reply was not posted: {exc}", error=str(exc))
        return ToolResult(ok=True, summary=f"Posted forum reply to post {res['reply_to_post_id']}.", data=res)

    def _reply_preview(args: dict[str, Any]) -> tuple[str, str, str]:
        where = args.get("discussion_title") or f"post #{args.get('post_id', '?')}"
        body = f"Visible to everyone in the course.\nIn reply to: {where}\n\n{str(args.get('message') or '')[:400]}"
        return "Post Moodle forum reply", body, "Post"

    return [
        ToolSpec(
            name="moodle_list_messages",
            description=(
                "Read the student's Moodle private messages. Without conversation_id: list conversations "
                "(who, unread count, last message, conversation_id). With conversation_id: read that "
                "conversation's latest messages. Never marks messages as read."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "conversation_id": {"type": "string", "description": "Optional conversation_id from a previous call."},
                    "limit": {"type": "integer", "description": "Max conversations or messages to return (default 15)."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="moodle",
            handler=_list_messages,
        ),
        ToolSpec(
            name="moodle_get_discussion_posts",
            description=(
                "Read Moodle course forums. With course_code: list recent discussions in all of that course's "
                "forums (optionally filtered by query) with their discussion_id. With discussion_id: read every "
                "post and reply in that discussion, including post_id values needed to reply."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "course_code": {"type": "string", "description": "Course code or Moodle course id (to list discussions)."},
                    "discussion_id": {"type": "string", "description": "discussion_id from a previous call (to read posts)."},
                    "query": {"type": "string", "description": "Optional keyword to filter discussions by subject or text."},
                    "limit": {"type": "integer", "description": "Max discussions or posts to return."},
                },
            },
            risk_tier=RiskTier.READ,
            badge_key="moodle",
            handler=_get_discussion_posts,
        ),
        ToolSpec(
            name="moodle_send_message",
            description=(
                "Send a Moodle private message. Use to_self=true to send to the student's own private "
                "self-conversation (notes to self), or conversation_id from moodle_list_messages to reply in "
                "an existing conversation. ALWAYS pauses for user approval first."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Plain-text message body."},
                    "to_self": {"type": "boolean", "description": "true = send to the student's own self-conversation."},
                    "conversation_id": {"type": "string", "description": "Existing conversation_id to send into."},
                    "recipient_name": {"type": "string", "description": "Optional display name for the approval card."},
                },
                "required": ["text"],
            },
            risk_tier=RiskTier.CONFIRM,
            badge_key="moodle",
            handler=_send_message,
            preview_builder=_send_preview,
            precheck=_send_precheck,
        ),
        ToolSpec(
            name="moodle_post_forum_reply",
            description=(
                "Reply to a post in a Moodle course forum (post_id from moodle_get_discussion_posts). "
                "Everyone in the course can see it. ALWAYS pauses for user approval first."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "post_id": {"type": "string", "description": "post_id of the post being replied to."},
                    "message": {"type": "string", "description": "Plain-text reply body."},
                    "subject": {"type": "string", "description": "Optional subject (default 'Re:')."},
                    "discussion_title": {"type": "string", "description": "Optional discussion title for the approval card."},
                },
                "required": ["post_id", "message"],
            },
            risk_tier=RiskTier.CONFIRM,
            badge_key="moodle",
            handler=_reply_forum,
            preview_builder=_reply_preview,
            precheck=_reply_precheck,
        ),
    ]
