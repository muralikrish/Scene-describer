# iPhone Deployment Options Without a Paid Apple Developer Account

You do **not** need a paid Apple Developer Program membership ($99/year) to run your own app on your personal iPhone. Below are all free options, ranked by ease of use.

---

## Option 1: Free Apple ID Signing in Xcode *(Recommended starting point)*

Xcode allows any free Apple ID to sign and sideload apps onto a personally-owned device.

### How to set it up

1. In Xcode, select your project in the Navigator
2. Go to the **Signing & Capabilities** tab
3. Check **Automatically manage signing**
4. Under **Team**, click **Add Account…**
5. Sign in with any Apple ID — a free one works
6. Xcode assigns you a **Personal Team** (shown as "Your Name (Personal Team)")
7. Connect your iPhone via USB
8. Select your iPhone in the toolbar destination picker
9. Press **Cmd+R**

### First-time iPhone trust setup

After the app installs for the first time, iOS will block it until you trust the certificate:

1. On iPhone: **Settings → General → VPN & Device Management**
2. Tap your Apple ID email address
3. Tap **Trust "your@email.com"**
4. Tap **Trust** in the confirmation dialog

The app will now open normally.

### The one limitation: 7-day certificate expiry

Apps signed with a free Apple ID are valid for **7 days only**. After expiry, the app icon shows an "Unable to open" error. Fix: open Xcode, reconnect your iPhone, and press Cmd+R again. The re-sign takes about 10 seconds.

> Note: You can have at most **3 app IDs** registered under a free Personal Team at once. Deleting an app does not immediately free a slot — slots reset on a rolling basis.

---

## Option 2: AltStore *(Automates the 7-day refresh)*

[AltStore](https://altstore.io) is a free tool that runs a background helper (`AltServer`) on your Mac. It automatically re-signs your app over Wi-Fi before the 7-day certificate expires, so you never have to think about it.

### Setup

1. **On your Mac:** Download and install AltServer from [altstore.io](https://altstore.io)
2. AltServer runs in the menu bar
3. **On your iPhone:** Connect via USB, then use AltServer to install AltStore onto your device
4. Open AltStore on your iPhone → tap the **+** button → select your `.ipa` file

### Sideloading the Scene Describer app via AltStore

In Xcode, export an `.ipa`:
1. **Product → Archive**
2. In the Organizer window → **Distribute App**
3. Choose **Custom → Ad Hoc** or **Development** → export
4. Transfer the `.ipa` to AltStore on your iPhone

AltStore re-signs the app automatically every 7 days as long as AltServer is running on your Mac and both devices are on the same Wi-Fi network.

---

## Option 3: iOS Simulator *(No iPhone required)*

The iOS Simulator is built into Xcode. It runs entirely on your Mac — no device, no certificate, no signing at all.

### What works

| Feature | In Simulator |
|---|---|
| SwiftUI layout | ✅ Full |
| CoreML model loading | ✅ Full |
| Speech output | ✅ Plays through Mac speakers |
| All UI controls | ✅ Full |
| Camera preview | ❌ Black screen |
| Live predictions | ❌ No camera feed |
| Neural Engine | ❌ Runs on CPU instead |

### How to run in Simulator

1. In Xcode toolbar, click the destination picker (where it says a device name)
2. Choose **iPhone 16 Pro** (or any simulated device)
3. Press **Cmd+R**

The app launches in a simulated iPhone window on your Mac desktop. The status dot turns green (model loaded), but the prediction card stays at "Scanning scene…" because there is no camera.

### Testing classification in the Simulator

Add a test image named `test_scene.jpg` to your Xcode project, then temporarily add this helper to `SceneClassifier.swift`:

```swift
// Simulator testing only — remove before device deployment
func classifyTestImage() {
    guard let image   = UIImage(named: "test_scene"),
          let cgImage = image.cgImage,
          let request = classificationRequest else { return }
    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    try? handler.perform([request])
}
```

Call it from `ContentView` inside `.onAppear`:
```swift
.onAppear {
    wirePipeline()
    classifier.classifyTestImage()   // Simulator only
}
```

---

## Option 4: Sideloadly *(Alternative to AltStore)*

[Sideloadly](https://sideloadly.io) is another free Mac app for sideloading `.ipa` files. It uses the same free Apple ID signing mechanism as Xcode — the same 7-day limit applies, but the refresh must be done manually.

### How to use

1. Build and export an `.ipa` from Xcode (Product → Archive → Distribute)
2. Open Sideloadly
3. Connect your iPhone via USB
4. Drag the `.ipa` into Sideloadly
5. Enter your free Apple ID credentials
6. Click **Start** — Sideloadly signs and installs the app

Useful if you want to install on a device that is not your primary development machine.

---

## Comparison Summary

| Option | Cost | Camera Works | 7-Day Refresh | Effort |
|---|---|---|---|---|
| **Xcode Free Signing** | Free | ✅ Yes | Manual (10s re-run) | Minimal |
| **AltStore** | Free | ✅ Yes | Automatic over Wi-Fi | Low |
| **iOS Simulator** | Free | ❌ No | No expiry | None |
| **Sideloadly** | Free | ✅ Yes | Manual | Low |

---

## Recommended Path

1. **First:** Run in the Simulator to confirm the app builds, the model loads (green dot), and the UI is correct.
2. **Then:** Use **Xcode Free Signing** to get it on your iPhone within minutes.
3. **If the 7-day limit becomes annoying:** Install **AltStore** to automate re-signing over Wi-Fi.

---

## Minimum Device Requirements

For Neural Engine (ANE) acceleration — which gives <50 ms inference:

| Device | Chip | ANE |
|---|---|---|
| iPhone XS / XR (2018) | A12 Bionic | ✅ |
| iPhone 11 series | A13 Bionic | ✅ |
| iPhone 12 series | A14 Bionic | ✅ (fastest) |
| iPhone SE (2nd gen) | A13 Bionic | ✅ |
| Older than iPhone XS | A11 or earlier | ❌ Falls back to GPU |

The app will still run on older devices — just slower (GPU path instead of ANE), and the `computeUnits = .all` setting handles the fallback automatically.
