# LLM Video Tag Plugin

This Stash plugin suggests tags for video scenes using a vision-capable LLM (OpenAI-compatible API) combined with ffmpeg scene detection.

Features
- Adds a UI dropdown action on the scene page: "Tag scene (LLM)".
- Adds a list-page dropdown action on `/scenes`: "Auto-tag scenes (LLM)…" for batch tagging.
- Supports batch tagging a background job with progress, cancellation, and auto-applied tags (no per-item review).
- Detects scene changes via ffmpeg's `select` filter and extracts keyframes at scene boundaries.
- Supplements scene-change frames with evenly-spaced frames to reach a configurable target count.
- Sends extracted frames (base64-encoded PNGs, kept entirely in memory) to your configured LLM endpoint.
- Displays suggested tags in a selection modal with live progress and the LLM's reasoning output.
- Optionally provides the LLM with existing tag names, descriptions, and custom tag images for better matching.
- Applies selected tags to the scene via GraphQL mutations (creates new tags as needed).
- Registers as a task via `window.registerTask` for task-compatible UIs.

Notes
- Requires **ffmpeg** and **ffprobe** on the system PATH.
- The Python backend uses only the standard library — no pip packages are required.
- The plugin writes intermediate results to a `results/` directory (served as plugin assets for the UI).
  - Streaming progress files are deleted once the final result is written.
  - Batch runs write a `batch_<request_id>.json` status file that is updated after each scene until `finished: true`.
  - Completed result files (including batch status files) are automatically cleaned up on the next plugin run if older than 1 hour.
- Frame extraction is entirely in-memory; no frame files are written to disk.

Configuration (Settings)
- **llmBaseUrl** (env: `LLM_BASE_URL`; default `http://localhost:11434/v1`) — OpenAI-compatible API base URL.
- **llmModel** (env: `LLM_MODEL`; default `gemma3:4b-it-q8_0`) — Model name for tagging.
- **llmTemp** (env: `LLM_TEMP`; default `0.7`) — Sampling temperature.
- **llmMaxTokens** (env: `LLM_MAX_TOKENS`; default `-1` = backend default) — Maximum tokens to request.
- **llmTimeout** (env: `LLM_TIMEOUT`; default `3600`) — Timeout in seconds for LLM requests.
- **sceneThreshold** (env: `LLM_SCENE_THRESHOLD`; default `0.3`) — ffmpeg scene detection sensitivity (0.0–1.0). Higher values detect fewer scene changes.
- **maxFrames** (env: `LLM_MAX_FRAMES`; default `20`) — Maximum number of frames to extract and send to the LLM.
- **frameWidth** (env: `LLM_FRAME_WIDTH`; default `640`) — Resize extracted frames to this width in pixels (`-1` to keep original size).
- **includeTagDescriptions** (env: `LLM_INCLUDE_TAG_DESCRIPTIONS`; default `true`) — Send tag descriptions alongside tag names in the LLM prompt.
- **includeTagImages** (env: `LLM_INCLUDE_TAG_IMAGES`; default `false`) — Send each tag's custom image to help the LLM visually match tags. Only tags with manually-set images are included; generated default placeholders are skipped.
- **autoDeselectNew** (BOOLEAN; default `false`) — Start with suggestions that don't match an existing tag (badged `new`) unchecked in the selection modal.
- **batchAllowCreateNewTags** (BOOLEAN; default `false`) — In batch mode, allow creating tags that don't match an existing tag name or alias. When off, batch runs only apply tags that already exist.
- **batchSkipAlreadyTagged** (BOOLEAN; default `false`) — In batch mode, skip scenes that already have at least one tag. Default off processes every scene in scope.
- **zzdebugTracing** (BOOLEAN; default `false`) — Enables extra debug logging.

Configuration (Environment Variables)
- `LLM_API_KEY`: API key for authenticated LLM endpoints.
- `LLM_TAG_PROMPT`: Custom system prompt override for the tagging assistant.

Installation
1. Ensure **ffmpeg** and **ffprobe** are installed and available on the system PATH.
2. Place this folder in your Stash plugins directory as `llm_video_tag`.
3. Reload plugins in the Stash UI.

Usage
- Open a scene page and use the operations menu (three dots) to run "Tag scene (LLM)", or use the registered task if your UI supports it.
- A modal will open showing LLM progress and reasoning, then suggested tags with checkboxes. Select the tags you want and click "Apply Tags".
- Use the `Deselect new` button (next to "Select all" / "Clear") to uncheck suggestions that would create new tags, keeping only matches to existing tags.

Batch Tagging (List Page)
- Open `/scenes` (the main scene list page; this action is not added to scene detail, marker, or other sub-list pages) and use the operations menu (three dots) → "Auto-tag scenes (LLM)…".
- Target scope: if any scene cards/rows are selected via their checkboxes, only those scenes are tagged; otherwise all scene cards/rows rendered on the current page are tagged.
- A confirmation dialog shows how many scenes will be tagged and warns that tags are applied automatically without per-item review. It includes checkboxes for "Allow creating new tags" and "Skip already-tagged scenes", pre-filled from the plugin settings above; changing them in the dialog overrides the settings for that run.
- Starting runs one server-side background job (`mode: tag_scene_batch`) that loops over the scenes sequentially, matches LLM tags to existing tags, creates tags when allowed, and applies them via GraphQL. You can close the tab while it runs.
- The dialog shows progress and counters, and can cancel the job via `stopJob(job_id)`. Per-scene failures are recorded in the status file and do not abort the batch.
- Alias-only matches are applied to the alias owner tag id in batch mode (unlike the interactive single-scene modal, which discards alias-only suggestions).
- The existing single-scene "Tag scene (LLM)" modal flow on scene detail pages is unchanged.
