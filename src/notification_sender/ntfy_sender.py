# -*- coding: utf-8 -*-
"""ntfy notification sender."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Optional, Tuple
from urllib.parse import quote, unquote, urlparse, urlunparse

import requests

from src.config import Config
from src.formatters import strip_hidden_markdown_metadata


logger = logging.getLogger(__name__)

def resolve_ntfy_endpoint(ntfy_url: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Split NTFY_URL into server root and topic from the final path segment."""
    raw_url = (ntfy_url or "").strip().rstrip("/")
    if not raw_url:
        return None, None

    try:
        parsed = urlparse(raw_url)
        _ = parsed.port
    except ValueError:
        return None, None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None, None

    path_segments = [segment for segment in parsed.path.split("/") if segment]
    if not path_segments:
        return None, None

    topic = unquote(path_segments[-1]).strip()
    if not topic:
        return None, None

    root_path = "/".join(path_segments[:-1])
    server_url = urlunparse(
        parsed._replace(
            path=f"/{root_path}" if root_path else "",
            params="",
            query="",
            fragment="",
        )
    ).rstrip("/")

    return server_url, topic


class NtfySender:
    """Send Markdown text or upload long reports as ntfy attachments."""

    def __init__(self, config: Config):
        self._ntfy_url = getattr(config, "ntfy_url", None)
        self._ntfy_token = getattr(config, "ntfy_token", None)
        self._webhook_verify_ssl = getattr(config, "webhook_verify_ssl", True)

    def _is_ntfy_configured(self) -> bool:
        return bool(self._ntfy_url)

    def _resolve_ntfy_endpoint(self) -> Tuple[Optional[str], Optional[str]]:
        return resolve_ntfy_endpoint(self._ntfy_url)

    def send_to_ntfy(
        self,
        content: str,
        title: Optional[str] = None,
        *,
        timeout_seconds: Optional[float] = None,
    ) -> bool:
        """Publish UTF-8 text and attach reports that exceed the inline limits."""
        if not self._is_ntfy_configured():
            logger.warning("ntfy URL not configured, skipping notification")
            return False

        server_url, topic = self._resolve_ntfy_endpoint()
        if not server_url or not topic:
            logger.error("NTFY_URL must be a full endpoint including the topic path, e.g. https://ntfy.sh/my-topic")
            return False

        if title is None:
            date_str = datetime.now().strftime("%Y-%m-%d")
            title = f"📈 股票分析报告 - {date_str}"
        sanitized_content = strip_hidden_markdown_metadata(content).strip()

        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "daily_stock_analysis",
        }
        token = (self._ntfy_token or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"

        payload = {
            "topic": topic,
            "title": title,
            "message": sanitized_content,
            "markdown": True,
        }

        publish_url = server_url
        json_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_kwargs = {"data": json_body}
        encoded_content = sanitized_content.encode("utf-8")
        if len(encoded_content) > 4096 or len(json_body) > 8192:
            publish_url = f"{server_url}/{quote(topic, safe='')}"
            headers["Content-Type"] = "text/markdown; charset=utf-8"
            headers["Filename"] = f"report_{datetime.now():%Y%m%d_%H%M%S}.md"
            request_kwargs = {
                "data": encoded_content,
                "params": {"title": title, "message": "Full report attached."},
            }

        try:
            response = requests.post(
                publish_url,
                **request_kwargs,
                headers=headers,
                timeout=timeout_seconds or 10,
                verify=self._webhook_verify_ssl,
            )
            if 200 <= response.status_code < 300:
                logger.info("ntfy message sent successfully")
                return True

            logger.error("ntfy request failed: HTTP %s", response.status_code)
            logger.debug("ntfy response body: %s", response.text)
            return False
        except requests.exceptions.Timeout:
            logger.error("Failed to send ntfy message: request timed out")
            return False
        except requests.exceptions.RequestException as exc:
            logger.error("Failed to send ntfy message: network request error")
            logger.debug("ntfy request exception type: %s", type(exc).__name__)
            return False
        except Exception as exc:
            logger.error("Failed to send ntfy message: unknown error")
            logger.debug("ntfy unknown exception type: %s", type(exc).__name__)
            return False
