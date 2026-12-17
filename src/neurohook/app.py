"""Gradio web API and demo page for the HookScorer.

The MCP server calls this app's ``/predict`` endpoint.
"""

from __future__ import annotations

from neurohook.scoring import CONTENT_ONLY_MODE, FULL_MODE, HookScorer

DESCRIPTIONS = {
    FULL_MODE: (
        "Predicted brain response (TRIBE v2) + content features → hook score and weakest seconds."
    ),
    CONTENT_ONLY_MODE: (
        "CPU mode: content features only (CLIP, motion, loudness), no brain model. "
        "Slightly less accurate than the full GPU version."
    ),
}


def build_app(scorer: HookScorer):
    """Creates the Gradio interface for video scoring.

    Args:
        scorer: Ready-to-use scorer. Its mode (full or content-only) is shown
            on the page.

    Returns:
        Gradio Interface. Call ``.launch()`` to start it (``share=True`` on
        Colab for a public link).
    """
    import gradio as gr

    # The parameter name becomes the API parameter name: keep it in sync with
    # mcp-server/src/neurohookApi.ts.
    def predict(video_path: str) -> dict:
        return scorer.score(video_path).to_dict()

    return gr.Interface(
        fn=predict,
        inputs=gr.Video(label="Upload a short video (the first 10 s are scored)"),
        outputs=gr.JSON(label="NeuroHook result"),
        title="NeuroHook: predict your video's hook",
        description=DESCRIPTIONS[scorer.mode],
        flagging_mode="never",
    )
