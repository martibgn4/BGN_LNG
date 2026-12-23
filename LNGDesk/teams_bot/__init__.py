"""Marti on Teams: answers desk questions posted in a Teams channel.

Power Automate moves each channel message into a OneDrive folder; ``worker`` runs the
Marti agent on it through the Claude Agent SDK on this PC (where Bloomberg runs) and
writes the reply back for Power Automate to post. See ``SETUP.md``.
"""
