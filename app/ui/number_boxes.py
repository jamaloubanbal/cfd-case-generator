"""Number boxes without the browser's own "Please select a valid value" message.

Streamlit gives each number box a step, and browsers call any typed value that is not a whole number of steps from
the minimum invalid: a wrong and sometimes very long message on hover (limits and types are checked by Streamlit).
A browser leaves the message out when the box has a title, even an empty one."""

import inspect

import streamlit as st

_SCRIPT = """<script>
if (!window.cfdNumberBoxes) {
  window.cfdNumberBoxes = true;
  document.addEventListener("mouseover", (e) => {
    if (e.target.matches?.('input[type="number"]:not([title])')) e.target.setAttribute("title", "");
  }, true);
}
</script>"""


def hide_browser_messages() -> None:
    if "unsafe_allow_javascript" in inspect.signature(st.html).parameters:       # older Streamlit: the message stays
        st.html(_SCRIPT, unsafe_allow_javascript=True)
