from models.page import Page


def test_page_to_dict_includes_generation_debug_info():
    page = Page(project_id='project-1', order_index=0, status='COMPLETED')
    page.set_generation_debug_info({
        'text_model_used': None,
        'text_model_used_in_this_run': False,
        'configured_text_model': 'gemini-3-flash-preview',
        'image_model_used': 'gemini-2.5-flash-image',
        'image_prompt': 'draw a spring forest',
        'image_model_text_response': 'Soft green leaves and warm light.',
        'image_model_response_summary': 'The model returned an image and accompanying text explanation.',
        'generated_at': '2026-03-27T00:00:00',
    })

    data = page.to_dict()

    assert 'generation_debug_info' in data
    assert data['generation_debug_info']['image_model_used'] == 'gemini-2.5-flash-image'
    assert data['generation_debug_info']['text_model_used_in_this_run'] is False
