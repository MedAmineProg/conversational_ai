"""Intent classification endpoints + runtime classifier controls."""

import logging

from fastapi import APIRouter, Depends, HTTPException

from server.dependencies import get_assistant, get_classifier
from server.models import ClassifierSwitchRequest, NLURequest, NLUResponse
from server.nlu.classifier_config import ClassifierType
from server.services.assistant import AssistantService

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/nlu/", response_model=NLUResponse)
async def natural_language_understanding(
    request: NLURequest, assistant: AssistantService = Depends(get_assistant)
):
    try:
        intent, entities, confidence = await assistant.classify(request.text)
        logger.info(f"NLU - Intent: {intent}, Confidence: {confidence:.3f}")
        return NLUResponse(text=request.text, intent=intent, entities=entities, confidence=confidence)
    except Exception as e:
        logger.error(f"Error in NLU endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error during NLU processing: {str(e)}")


@router.get("/classifier/info")
async def classifier_info(classifier=Depends(get_classifier)):
    try:
        return {"status": "success", "classifier_info": classifier.get_classifier_info()}
    except Exception as e:
        logger.error(f"Error getting classifier info: {e}")
        raise HTTPException(status_code=500, detail=f"Error getting classifier info: {str(e)}")


@router.post("/classifier/switch")
async def switch_classifier(request: ClassifierSwitchRequest, classifier=Depends(get_classifier)):
    try:
        new_type = ClassifierType(request.type.lower())
    except ValueError:
        valid = [t.value for t in ClassifierType]
        raise HTTPException(status_code=400, detail=f"Invalid classifier type '{request.type}'. Valid types: {valid}")

    try:
        classifier.switch_classifier(new_type)
        return {
            "status": "success",
            "message": f"Switched to {new_type.value} classifier",
            "classifier_info": classifier.get_classifier_info(),
        }
    except Exception as e:
        logger.error(f"Error switching classifier: {e}")
        raise HTTPException(status_code=500, detail=f"Error switching classifier: {str(e)}")


@router.post("/classifier/clear-cache")
async def clear_classifier_cache(
    classifier=Depends(get_classifier), assistant: AssistantService = Depends(get_assistant)
):
    try:
        classifier.clear_caches()
        assistant.clear_nlu_cache()
        return {"status": "success", "message": "All classifier caches cleared"}
    except Exception as e:
        logger.error(f"Error clearing classifier cache: {e}")
        raise HTTPException(status_code=500, detail=f"Error clearing cache: {str(e)}")
