"""Gradio entry point for Basketball Play Search."""

import json

from basketball_search.commentary import DEMO_QUESTION, ROOT, answer_question, evidence_for


def build_app():
    import gradio as gr

    play, = json.loads((ROOT / "play-analysis/demo-play.json").read_text(encoding="utf-8"))
    demo_images = ROOT / "play-analysis/demo"
    with gr.Blocks(title="Basketball Play Search") as app:
        gr.Markdown("# Basketball Play Search\n2021 Lakers–Warriors play-in broadcast")
        with gr.Tab("Watch the evidence"):
            gr.Markdown(
                f"**{DEMO_QUESTION}**\n\n"
                "Anthony Davis · [Watch at 1:10:33](https://www.youtube.com/watch?v=LPDnemFoqVk&t=4233s)"
            )
            gr.Textbox(value=evidence_for(DEMO_QUESTION), label="Broadcast commentary", interactive=False, lines=5)
            gr.Markdown(
                f"**{play['key_player']} · {play['description'].capitalize()}** · "
                "[Watch at 3:30](https://www.youtube.com/watch?v=LPDnemFoqVk&t=210s)"
            )
            with gr.Row():
                gr.Image(value=str(demo_images / "frame.png"), label="Annotated broadcast frame", interactive=False)
                gr.Image(value=str(demo_images / "court.png"), label="Estimated court positions", interactive=False)
        with gr.Tab("Ask a question"):
            gr.Markdown("The first live question loads the model. A GPU is recommended.")
            question = gr.Textbox(label="Broadcast question", value=DEMO_QUESTION)
            ask = gr.Button("Ask", variant="primary")
            answer = gr.Textbox(label="Answer", interactive=False)
            evidence = gr.Textbox(label="Retrieved commentary", interactive=False, lines=8)
            for event in (ask.click, question.submit):
                event(answer_question, inputs=question, outputs=[answer, evidence])
    return app


if __name__ == "__main__":
    build_app().queue(default_concurrency_limit=1).launch()
