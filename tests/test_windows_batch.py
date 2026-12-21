import sys
import unittest
from unittest.mock import Mock, patch

from retype.config import Config
from retype.daemon import RetypeDaemon
from retype.input_io import RawKeyEvent
from retype.keycodes import KEY_A, KEY_B, KEY_LEFT, KEY_SPACE, KeyStroke


class TestBatch(unittest.TestCase):
    def setUp(self):
        self.keyboard = Mock()
        self.keyboard.replace_batch.return_value = True
        self.monitor = Mock(supports_grab=False)
        self.monitor.read_nonblocking.return_value = []
        self.layout = Mock()
        self.daemon = RetypeDaemon(
            config=Config(pre_delete_settle_ms=0),
            layout_mgr=self.layout, detector=Mock(), monitor=self.monitor, vkbd=self.keyboard,
        )
        self.space = KeyStroke(KEY_SPACE, False)
        self.a = KeyStroke(KEY_A, False)
        self.b = KeyStroke(KEY_B, False)

    def test_held_space_and_next_letter(self):
        self.daemon._held_keys.add(KEY_SPACE)
        self.monitor.read_nonblocking.side_effect = [[], [RawKeyEvent(KEY_B, 1, False, "kbd", 1)]]
        result = self.daemon._perform_typo_replace_passive(3, [self.a], self.space)
        self.assertEqual(result, (True, [self.b]))
        self.monitor.poll.assert_not_called()
        self.keyboard.replace_batch.assert_called_once_with(5, [self.a, self.space, self.b])

    def test_key_during_switch(self):
        self.monitor.read_nonblocking.side_effect = [[], [RawKeyEvent(KEY_B, 1, False, "kbd", 1)]]
        self.daemon._perform_replace_passive([self.a], self.space, "il")
        self.keyboard.replace_batch.assert_called_once_with(3, [self.a, self.space, self.b])

    def test_cursor_movement_cancels_edit(self):
        self.monitor.read_nonblocking.side_effect = [[], [RawKeyEvent(KEY_LEFT, 1, False, "kbd", 1)]]
        self.assertFalse(self.daemon._perform_replace_passive([self.a], self.space, "il")[0])
        self.keyboard.replace_batch.assert_not_called()

    def test_failed_switch_does_not_delete(self):
        self.layout.switch_to.return_value = False
        self.assertFalse(self.daemon._perform_replace_passive([self.a], self.space, "il")[0])
        self.keyboard.send_backspaces.assert_not_called()
        self.keyboard.replace_batch.assert_not_called()

    @unittest.skipUnless(sys.platform == "win32", "Win32 SendInput")
    def test_single_input_sequence(self):
        from retype.platform_win import WindowsVirtualKeyboard, user32
        with patch.object(user32, "SendInput", return_value=8) as send:
            self.assertTrue(WindowsVirtualKeyboard().replace_batch(1, [KeyStroke(KEY_A, True), self.space]))
        send.assert_called_once()
        events = send.call_args.args[1]
        self.assertEqual([e.u.ki.wVk for e in events], [8, 8, 0xA0, 65, 65, 0xA0, 32, 32])
        self.assertEqual([e.u.ki.dwFlags for e in events], [0, 2, 0, 0, 2, 2, 0, 2])
