# Changelog

Versions are plain numbers that go up by one with each release of this port: 0.16 comes after 0.15. They are not Keystone's
own versions; each entry names the Keystone release it is built on. 0.13 to 0.15 were first published as
`v0.1.15-cloudkey.1` to `v0.1.15-cloudkey.3`.

The installer and the weekly update always use the newest `main` and `cloudkey` branches, not a tag. The tags show what
changed and when.

## 0.15 (2026-12-30)
Keystone's source is the `cloudkey` branch at `3d22d7d`, built on Keystone 0.1.15.

- An AI Summary that you ask for by hand in Protect should now arrive in time. Protect waits only 15 s, and most took
  longer. The description model is the same. It now stays loaded, Keystone takes the nearest key frame, and it uses only
  the names that the event already has.
- The light pulses blue after adoption until Protect sends the first camera event. If it keeps pulsing, README.md says what
  to do: turn Basic Understanding off and on in a web browser. Protect may send no events until then.
- The weekly update could not start its tests the first time it had something to install. It kept the old version and did not
  try the same changes again. That is fixed, and the fixed updater comes to an installed Cloud Key by itself.
- The CPU goes back to full speed at 80 °C instead of 75 °C after it got too hot. In a warm place it never cooled to
  75 °C, so it stayed slow. The limit is still 85 °C.

## 0.14 (2026-12-30)
Keystone's source is the `cloudkey` branch at `4c6d2d1`, built on Keystone 0.1.15.

- Speech-to-text uses more accurate models. `speech on` is now Parakeet 110M. The new `speech best` adds Parakeet 0.6B and
  lets it write down as much of a clip as time allows. On one-minute clips of a meeting with the microphone on the table,
  40% of the words were wrong with the first and 34% with the second. `features.sh speech small` goes back to the old model.
- Speech and descriptions run on this port's own fast code for this CPU: a clip that took 21 s takes 10 with the same model,
  and a description takes 7.4 s instead of 8.9. Run `features.sh speech on` or `speech best`, and `descriptions on`, again
  to get them.
- Search looks at sharper pictures (256x256): the right photo came first for 69% of test searches instead of 63%. Pictures
  saved earlier stay searchable. A better face finder finds 80% of the faces in a public test instead of 63%. An event takes
  a few seconds longer. New installs get both. An installed Cloud Key keeps what it has until it is installed again.
- BENCHMARKS.md lists the largest model that fits for each job, and estimates how many events an hour the Cloud Key keeps up
  with. README.md says what to clear before you pass a Cloud Key on.
- Clips are received in a way that should avoid a crash of the Cloud Key's old kernel, which happened once in testing.
  Its cause is likely but not proven.
- When the Cloud Key is too busy to finish a clip in time, Protect now gets the first part instead of nothing.
- A long clip starts sooner, so that its text arrives within the 120 seconds that Protect allows. A shorter one uses the large
  model for less of it, because it may already have waited for a description.

## 0.13 (2026-12-30)
First release. Keystone's source is the `cloudkey` branch at `5071bbf`, built on Keystone 0.1.15.

- An installer for any UniFi Cloud Key Gen1, with search, faces and licence plates.
- Adopt, Remove and the reset button work like on a real AI Key. A reinstall is the same device to Protect.
- The light is blue while adopted, white while not, and flashes white during a button reset.
- Weekly updates on the device, with tests before and a rollback after.
- Optional extras, off until you turn them on with `features.sh`: speech-to-text, written descriptions, and detection for
  third-party cameras. The camera one has not been tested with a real third-party camera.
- Benchmarks, and a script to measure your own Cloud Key.

Tested on one Cloud Key with Protect 7.4.119. README.md says what was and was not tested.
