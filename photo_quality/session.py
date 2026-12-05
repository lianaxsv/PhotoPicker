"""PhotoPick session policy: risky editing controls belong to one selected photo."""
from collections.abc import MutableMapping


def photo_selection_state(state: MutableMapping, new_photo: str) -> None:
    """Select a photo and clear potentially harmful edits when switching.

    Only resets when the selected filename actually changes. Called in the
    Streamlit button callback (before the next widget-instantiation pass).
    """
    if state.get('photopick_selected') != new_photo:
        state['photopick_selected'] = new_photo
        state['motion_deblur_enabled'] = False
        state['allow_risky_edits'] = False
