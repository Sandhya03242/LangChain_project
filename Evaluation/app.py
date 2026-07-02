import nltk
from evaluate.utils import launch_gradio_widget
import evaluate

def _download_and_process(self,dl_manager):
    nltk.download("punkt_tab")

def _compute(self, references,predictions):
    em=sum([r==p for r,p in zip(references,predictions)]/len(references))
    return {"extract_match":em}

module=evaluate.load("lvwerra/element_count")
launch_gradio_widget(module)
