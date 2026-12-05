"""The interactive menu redraws in place only on a real terminal."""

import io
import os
import unittest
from unittest.mock import patch

from nvparadise.console import menu, screen


class Terminal(io.StringIO):
    def isatty(self):
        return True


class ScreenTests(unittest.TestCase):
    def terminal(self):
        out, err = Terminal(), Terminal()
        streams = patch.multiple("sys", stdout=out, stderr=err)
        term = patch.dict(os.environ, {"TERM": "xterm-256color"})
        streams.start()
        term.start()
        self.addCleanup(streams.stop)
        self.addCleanup(term.stop)
        return err

    def test_plain_output_when_any_stream_is_not_a_terminal(self):
        with patch.multiple("sys", stdout=io.StringIO(), stderr=Terminal()):
            self.assertFalse(screen.available())
            with screen.session() as live:
                self.assertFalse(live)
        err = self.terminal()
        with patch.dict(os.environ, {"TERM": "dumb"}):
            self.assertFalse(screen.available())
        self.assertTrue(screen.available())
        self.assertEqual(err.getvalue(), "")

    def test_session_restores_the_terminal_after_an_error(self):
        err = self.terminal()
        with self.assertRaises(RuntimeError), screen.session() as live:
            self.assertTrue(live)
            raise RuntimeError("boom")
        output = err.getvalue()
        self.assertTrue(output.startswith(screen.ALTERNATE_SCREEN_ON + screen.CLEAR))
        self.assertTrue(output.endswith(screen.ALTERNATE_SCREEN_OFF))
        self.assertFalse(screen.live())

    def test_unavailable_choice_redraws_the_menu_with_its_reason(self):
        err = self.terminal()
        options = (("1", "Enable"), ("2", "Status"))
        with (
            screen.session(),
            patch("builtins.input", side_effect=["1", "2"]),
        ):
            choice = menu._menu_choice(
                options, title="RTX 3070", disabled={"1": "No matching GPU detected."}
            )
        self.assertEqual(choice, "2")
        frames = err.getvalue().split(screen.CLEAR)
        # Opening frame, the in-place redraw with the reason, then the frame for
        # the next screen after the accepted choice.
        self.assertEqual(len(frames), 4)
        self.assertIn("Unavailable: No matching GPU detected.", frames[2])
        self.assertIn("RTX 3070", frames[2])

    def test_selected_command_is_shown_after_leaving_the_menu(self):
        err = self.terminal()
        with patch.object(menu, "_home_argv", return_value=["overview", "--pci", "x"]):
            self.assertEqual(menu.interactive_argv(), ["overview", "--pci", "x"])
        tail = err.getvalue().split(screen.ALTERNATE_SCREEN_OFF)[-1]
        self.assertEqual(tail, "› nvparadise overview --pci x\n")


if __name__ == "__main__":
    unittest.main()
