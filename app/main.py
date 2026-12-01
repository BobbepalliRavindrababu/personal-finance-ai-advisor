
from app.ui.gradio_app import build_app


if __name__ == "__main__":
    demo = build_app()

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )
