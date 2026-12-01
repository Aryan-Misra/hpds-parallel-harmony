// Minimal WAV reader/writer (PCM 16/24/32-bit or 32-bit float, any number of channels).
#pragma once
#include <string>
#include "common.h"

// Reads a WAV file and mixes it down to mono. Returns false (with a message) on failure.
bool read_wav(const std::string& path, Audio& out, std::string& err);

// Writes mono audio as 32-bit float WAV.
bool write_wav(const std::string& path, const Audio& a, std::string& err);
// Writes mono audio as 16-bit PCM WAV (half the size; used for the generated datasets).
bool write_wav16(const std::string& path, const Audio& a, std::string& err);
