# Diabetes Risk Check (research prototype)
Not a substitute for professional medical diagnosis. Trained on the Osun State University (Nigeria) dataset only.

    pip install -r requirements.txt
    python -m ml.train        # ALWAYS run first: saved models only load with the library versions that trained them
    python -m ml.make_docs    # regenerates docs/MODEL_CARD.md from the new results
    flask --app app run
    pytest -q

Pages: Check, About, Evaluation. Docs in `docs/`: USER_GUIDE, MODEL_CARD, TEST_PLAN, HOW_IT_WAS_BUILT, VIVA.
