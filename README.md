
---
title: Lahdat Noor Quran Server
emoji: 🕌
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Lahdat Noor – Backend Server

Backend server for Lahdat Noor, an assistive system designed to support Deaf and Hard-of-Hearing (DHH) worshippers during congregational prayer.

The server processes audio captured from the Imam using NVIDIA NeMo FastConformer for Quranic recitation recognition and Azure Speech for prayer-related speech recognition.

It uses a Quran Locator and Word Cursor mechanism to identify and synchronize verified Quranic text, with controlled recovery when some recited words are not recognized.

The backend also manages broadcast sessions, prayer-state processing, and real-time publication of Quranic text and prayer guidance through Supabase Realtime.

This server is part of the Lahdat Noor graduation project developed at King Saud University.
