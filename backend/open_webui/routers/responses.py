"""OpenAI Responses API that runs the whole turn server-side, like the chat UI.

`/openai/responses` stays the raw proxy to the model's provider, as `/openai/chat/completions` next to
`/api/chat/completions`.
"""

from fastapi import APIRouter, Depends, HTTPException, Request
from open_webui.utils.auth import get_verified_user
from open_webui.utils.responses_run import cancel_response, get_response, openai_error, run_response

router = APIRouter()


@router.post('')
async def create_response(request: Request, form_data: dict, user=Depends(get_verified_user)):
    """Run the request as a saved chat turn: the model's tools, knowledge, filters and settings apply."""
    try:
        return await run_response(request, form_data, user)
    except HTTPException as e:
        return openai_error(e.status_code, e.detail)


@router.get('/{response_id}')
async def retrieve_response(request: Request, response_id: str, user=Depends(get_verified_user)):
    try:
        return await get_response(request, response_id, user)
    except HTTPException as e:
        return openai_error(e.status_code, e.detail)


@router.post('/{response_id}/cancel')
async def cancel(request: Request, response_id: str, user=Depends(get_verified_user)):
    try:
        return await cancel_response(request, response_id, user)
    except HTTPException as e:
        return openai_error(e.status_code, e.detail)
