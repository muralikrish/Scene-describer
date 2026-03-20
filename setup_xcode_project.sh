#!/bin/bash
# setup_xcode_project.sh
# Run this once from the Manning-Project root to scaffold
# the Xcode project. Requires Xcode command-line tools.
#
# Usage:
#   cd /path/to/Manning-Project
#   chmod +x setup_xcode_project.sh
#   ./setup_xcode_project.sh

set -e

PROJECT_NAME="SceneDescriber"
IOS_DIR="ios"
BUNDLE_ID="com.manning.scenedescriber"

echo "============================================="
echo "  SceneDescriber — Xcode Project Setup"
echo "============================================="

# 1. Verify Xcode is installed
if ! command -v xcodebuild &>/dev/null; then
  echo "ERROR: Xcode not found. Install Xcode from the Mac App Store first."
  exit 1
fi

XCODE_VERSION=$(xcodebuild -version | head -n 1)
echo "Found: $XCODE_VERSION"

# 2. Create the Xcode project using xcodegen if available,
#    otherwise print manual instructions.
if command -v xcodegen &>/dev/null; then
  echo ""
  echo "[1/2] Generating project.yml for XcodeGen…"
  cat > "$IOS_DIR/project.yml" <<YAML
name: $PROJECT_NAME
options:
  bundleIdPrefix: com.manning
  deploymentTarget:
    iOS: "16.0"
  xcodeVersion: "15.0"

targets:
  $PROJECT_NAME:
    type: application
    platform: iOS
    deploymentTarget: "16.0"
    sources:
      - path: $PROJECT_NAME
    info:
      path: $PROJECT_NAME/Info.plist
    settings:
      PRODUCT_BUNDLE_IDENTIFIER: $BUNDLE_ID
      SWIFT_VERSION: "5.9"
      DEVELOPMENT_TEAM: ""          # ← Fill in your Apple Developer Team ID
      CODE_SIGN_STYLE: Automatic
      TARGETED_DEVICE_FAMILY: "1"   # iPhone only
YAML

  echo "[2/2] Running XcodeGen…"
  cd "$IOS_DIR" && xcodegen generate
  echo ""
  echo "✓ $PROJECT_NAME.xcodeproj created in $IOS_DIR/"
  echo ""
  echo "Next steps:"
  echo "  1. Open ios/$PROJECT_NAME.xcodeproj in Xcode"
  echo "  2. Drag SceneDescriber.mlpackage into the project navigator"
  echo "  3. Set your Development Team in Signing & Capabilities"
  echo "  4. Connect your iPhone and press Run (Cmd+R)"

else
  echo ""
  echo "XcodeGen not found. Create the Xcode project manually:"
  echo ""
  echo "  1. Open Xcode → File → New → Project"
  echo "  2. Choose: iOS → App"
  echo "  3. Product Name : $PROJECT_NAME"
  echo "  4. Bundle ID    : $BUNDLE_ID"
  echo "  5. Interface    : SwiftUI"
  echo "  6. Language     : Swift"
  echo "  7. Save into    : Manning-Project/ios/"
  echo ""
  echo "  Then add all .swift files from ios/SceneDescriber/ to the project."
  echo ""
  echo "  Optional — install XcodeGen for automation:"
  echo "    brew install xcodegen"
  echo "    ./setup_xcode_project.sh"
fi
