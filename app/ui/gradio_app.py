
import gradio as gr

from app.agents.finance_agent import ask_finance_question
from app.voice.voice_service import speech_to_text, text_to_speech


def handle_text_question(question):
    """Process a finance question entered as text."""

    if not question or not question.strip():
        return "Please enter a question.", None, "No question provided."

    try:
        answer = ask_finance_question(question.strip())

        # Generate spoken version of the answer.
        audio_path = None
        try:
            audio_path = text_to_speech(answer)
            audio_status = "Audio generated successfully."
        except Exception as audio_error:
            audio_status = f"Answer generated, but audio generation failed: {audio_error}"

        return answer, audio_path, audio_status

    except Exception as error:
        return f"Unable to process your question: {error}", None, "Request failed."


def handle_voice_question(audio_file):
    """Transcribe voice input, generate an answer, and convert it to speech."""

    if not audio_file:
        return "", "Please record or upload an audio question.", None, "No audio provided."

    try:
        # Step 1: Convert speech into text.
        question = speech_to_text(audio_file)

        if not question or not question.strip():
            return "", "I couldn't understand the audio. Please try again.", None, "Transcription failed."

        # Step 2: Ask the finance agent.
        answer = ask_finance_question(question.strip())

        # Step 3: Convert the answer into speech.
        audio_path = None
        try:
            audio_path = text_to_speech(answer)
            audio_status = "Audio generated successfully."
        except Exception as audio_error:
            audio_status = f"Answer generated, but audio generation failed: {audio_error}"

        return question, answer, audio_path, audio_status

    except Exception as error:
        return "", f"Unable to process your voice question: {error}", None, "Request failed."


def build_app():
    """Build and return the Gradio application."""

    with gr.Blocks(title="Personal Finance AI Advisor") as demo:

        gr.Markdown(
            """
            # Personal Finance AI Advisor

            Get answers to Indian personal finance questions using
            financial knowledge retrieval and an AI assistant.

            **Ask questions about investments, financial planning, GST,
            gold and silver prices, and more.**
            """
        )

        with gr.Tabs():

            # Text-based interaction
            with gr.Tab("Ask with Text"):

                text_question = gr.Textbox(
                    label="Your Finance Question",
                    placeholder="Example: What should I consider before investing?",
                    lines=3
                )

                text_submit = gr.Button(
                    "Get Answer",
                    variant="primary"
                )

                text_answer = gr.Textbox(
                    label="AI Advisor's Answer",
                    lines=8,
                    interactive=False
                )

                text_audio = gr.Audio(
                    label="Spoken Answer",
                    type="filepath"
                )

                text_status = gr.Textbox(
                    label="Status",
                    interactive=False
                )

                text_submit.click(
                    fn=handle_text_question,
                    inputs=text_question,
                    outputs=[text_answer, text_audio, text_status]
                )

            # Voice-based interaction
            with gr.Tab("Ask with Voice"):

                voice_input = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    format="wav",
                    label="Record or Upload Your Finance Question"
                )

                voice_submit = gr.Button(
                    "Process Voice Question",
                    variant="primary"
                )

                transcribed_question = gr.Textbox(
                    label="Transcribed Question",
                    interactive=False
                )

                voice_answer = gr.Textbox(
                    label="AI Advisor's Answer",
                    lines=8,
                    interactive=False
                )

                voice_audio = gr.Audio(
                    label="Spoken Answer",
                    type="filepath"
                )

                voice_status = gr.Textbox(
                    label="Status",
                    interactive=False
                )

                voice_submit.click(
                    fn=handle_voice_question,
                    inputs=voice_input,
                    outputs=[
                        transcribed_question,
                        voice_answer,
                        voice_audio,
                        voice_status
                    ]
                )

        gr.Markdown(
            """
            ---
            **Disclaimer:** This application provides educational
            information and should not be treated as personalized
            financial, investment, or tax advice.
            """
        )

    return demo
