# In-app updates on Windows: plan

Written on 2026-12-23. The Windows app gets the same button as the Mac app: *About > Check for updates* looks for a new version, downloads its installer, checks its signature and installs it. On macOS this is done by Sparkle; on Windows by [WinSparkle](https://winsparkle.org), with the same key.

## What the user sees

1. They press **Check for updates**. Nothing goes online before that.
2. WinSparkle's own window says that the app is up to date, or offers the new version.
3. *Install update* downloads the installer and checks its signature. A second *Install update* starts it.
4. If a transcription or a download is running, the app finishes it first, as on a Mac.
5. The app closes, the installer shows a small progress window without questions, and the new version opens.

A build without an update key, the app run from the source, and the app in a browser have no updater: the button opens the releases page, as before.

## Facts this plan rests on

All read in the sources of WinSparkle 0.9.4, Sparkle 2.10.1 and Inno Setup 6.7, and the marked ones tried with the real library on 2026-12-23.

- **WinSparkle installs unsigned updates when it has no valid key.** `win_sparkle_set_eddsa_public_key` returns 0 for a bad key and then stores none. The app must stop there.
- Key and signature are the same as Sparkle's: base64 of 32 and of 64 bytes, plain Ed25519 over the file. The Mac's key works unchanged.
- WinSparkle checks no signature of the feed, only of the downloaded file. The feed decides the version number, the installer's command line and the release notes it shows as HTML.
- It treats a feed item without `sparkle:os` as a Windows download, and Sparkle's feed tool writes the Mac item without it. Sparkle's tool cannot describe an `.exe`.
- `win_sparkle_init` asks the user about automatic checks, or starts them, unless the stored setting says no.
- It starts the installer first and asks the app to quit afterwards. Inno Setup checks the app's mutex when it starts and shows a message box if the app still runs, also with `/SILENT`. With `/SUPPRESSMSGBOXES` it gives up without a word.
- The app can take over starting the installer (tried): WinSparkle hands over the path of the verified file and then asks the app to quit.
- The settings can be kept by the app instead of the registry (tried).
- The downloaded installer stays in `%TEMP%\Update-<id>` until WinSparkle is started the next time.
- `SaidBy.exe` has no version resource, so the app has to tell WinSparkle its name and version.
- All of WinSparkle's errors go to the debugger output only. Its calls never fail visibly.
- The GitHub repository is now called `SaidBy`. The old addresses in the code only work through GitHub's redirect.

## Decisions

**The app.** `speech_app/updates.py` gets a second updater next to the Mac one.

- Nothing of WinSparkle is loaded before the first press of the button, and never in a helper process.
- Order on first use: name and version, the settings kept in memory with automatic checks off, English windows (the app has no other language), the feed address, the key. If the key is not accepted, WinSparkle is not started and the button opens the releases page.
- **The app starts the installer itself.** WinSparkle hands over the verified file; the app remembers it, waits for running work, closes its window and starts the installer as its last act. This removes the race with the installer's check for a running app, lets an update wait for a transcription, and means the installer's command line is fixed in the app and not taken from the unsigned feed.
- **The installer's version is checked too.** The installer carries its version inside the signed file. The app refuses a verified installer whose version is not higher than its own. Without this, someone who can change the feed, but has no key, could offer an old, correctly signed installer as new.
- **Nothing in the registry.** WinSparkle's settings live in memory for one run. The app writes down only the download folder, in its own data folder, and removes that folder at a later start.
- While a download runs, further presses of the button are ignored: WinSparkle would restart its window in the middle of it.
- The installer runs with `/SILENT /NOCANCEL /NORESTART /UPDATE=1`: a progress window, no questions, and no Cancel, because a cancelled update would leave the app without its libraries. Not `/VERYSILENT` and not `/SUPPRESSMSGBOXES`: a failure must be visible.

**The installer.** `packaging/installer.iss`:

- With `/UPDATE=1` it waits up to 30 seconds for the app to end before the check for a running app. A second copy of the app that stays open still gets the usual message.
- With `/UPDATE=1` it opens the app again at the end.
- It carries the app's version as its file version.

**The feed.** A second file, `appcast-windows.xml`, next to the Mac's `appcast.xml` in every release. The Mac feed stays exactly as Sparkle signs it.

- One item, marked `sparkle:os="windows-x64"`, with the version, the address of the installer, its size and signature.
- **No release notes in the Windows feed.** WinSparkle would show them as unsigned HTML in a second browser view, which also leaves a folder `%LOCALAPPDATA%\WinSparkle` behind. The window names the new version; the notes are on the releases page. This can be changed in one place if the notes are wanted more.

**The build.** `packaging/winsparkle.py` downloads WinSparkle 0.9.4, pinned by SHA-256 like Sparkle, and takes the 64-bit library and its licences. With `SPARKLE_PUBLIC_KEY` set it writes `build/update.json` (feed address and key) into the app; without it the app gets neither the file nor the library, and has no updater. The same rule as on the Mac.

**The release.** One workflow run builds both platforms and publishes them together:

1. `test`: as today.
2. `key`: works out the public key and checks that it is the key of the previous release. A minute, before the long builds.
3. `macos` and `windows`, side by side: build and start the app once. They get the public key only.
4. `publish`, on macOS because Sparkle's signing tool runs there: signs the disk image and writes `appcast.xml` as today, signs the installer and writes `appcast-windows.xml`, checks both, then creates the release as a draft, uploads the four files and publishes.

A release without one of the feeds would show the users of that platform an error, so nothing is published unless both builds worked. `build-installers.yml` goes away: *Run workflow* on the release does the same without publishing.

**Addresses.** Everything that names the repository uses `daiyk/SaidBy`.

## What is left on the PC

- `%LOCALAPPDATA%\SpeechSpeakerRecognition\update-download.txt` between an update and the next start but one, and the installer in `%TEMP%` until then.
- Nothing else: no registry key, no second browser profile.

## Limits to know

- The feed is protected by HTTPS and by who may change a GitHub release, not by a signature. What a changed feed can still do: hide an update, or offer a file that then fails the checks.
- WinSparkle reads the whole installer into memory to check it (300 MB now) and cannot check files of 2 GB or more.
- Its windows are light, in English, and cannot be styled.
- Neither the installer nor WinSparkle's library is code-signed. Windows may warn about the installer the first time, as it does for a download in the browser. Smart App Control, where it is switched on, blocks unsigned programs altogether.
- Two copies of the app can run at once. The installer waits for the one that asked for the update and then reports the other.

## Steps

1. The fetch script and the build, with tests.
2. The updater in the app, with tests that use a stand-in for the library and run on every platform.
3. The installer script.
4. The feed writer and the signing script, with tests.
5. The release workflow.
6. Notices, README, packaging notes, changelog.
7. A full update on a Windows PC with a throwaway key and a local feed: no update, an update, a wrong signature, an old installer offered as new, an update while a transcription runs, an update while a second copy is open.

## Done when

- A build without a key behaves as before.
- With a key, the seven cases of step 7 end as described, and nothing goes online before the button is pressed.
- The tests pass on Windows and macOS.
- The release workflow has been read through once more against GitHub's documentation. It cannot be run before it is on the default branch.
