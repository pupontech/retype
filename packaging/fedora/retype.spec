# Native Fedora RPM spec for Retype (prebuilt PyInstaller bundle + GTK4 UI).
# Build with packaging/build_linux_rpm.sh; it stages the bundle as Source0.

%global debug_package %{nil}
%global __os_install_post %{nil}
%{!?retype_version:%global retype_version 0.2.3}

Name:           retype
Version:        %{retype_version}
Release:        1%{?dist}
Summary:        Local keyboard layout switcher, typo fixer, and correction dashboard
License:        MIT
URL:            https://github.com/pupontech/retype
Source0:        retype-bundle.tar.gz
BuildArch:      x86_64

Requires:       glib2
Requires:       gtk4
Requires:       gtk4-layer-shell
Requires:       adwaita-icon-theme
Requires:       gnome-shell-extension-appindicator
Requires:       systemd
Requires:       udev
Requires(post):  udev
Requires(postun): udev

%description
Retype runs 100% locally and automatically fixes words typed in the wrong
keyboard layout (Hebrew/English) as well as small physical-keyboard typos.
Keystrokes never leave the computer.

This fork adds a native GTK4 dashboard styled after Cotabby, live correction
popups, persistent correction counters, correction history, and a Fedora RPM
package with desktop integration.

%prep
# Bundle is prebuilt by packaging/build_linux_rpm.sh.

%build
# Nothing to compile; the PyInstaller bundle is shipped in Source0.

%install
mkdir -p %{buildroot}/opt/retype
tar -xzf %{_sourcedir}/retype-bundle.tar.gz -C %{buildroot}/opt/retype

mkdir -p %{buildroot}%{_bindir}
ln -s /opt/retype/retype %{buildroot}%{_bindir}/retype

install -Dpm0644 %{buildroot}/opt/retype/70-retype.rules %{buildroot}%{_udevrulesdir}/70-retype.rules
install -Dpm0644 %{buildroot}/opt/retype/LICENSE %{buildroot}%{_datadir}/licenses/retype/LICENSE
install -Dpm0644 %{buildroot}/opt/retype/retype.service %{buildroot}%{_userunitdir}/retype.service
install -Dpm0644 %{buildroot}/opt/retype/retype-ui.service %{buildroot}%{_userunitdir}/retype-ui.service
install -Dpm0644 %{buildroot}/opt/retype/retype.desktop %{buildroot}%{_datadir}/applications/retype.desktop
for size in 128 256 512; do
    install -Dpm0644 %{buildroot}/opt/retype/icons/retype-${size}.png \
        %{buildroot}%{_datadir}/icons/hicolor/${size}x${size}/apps/retype.png
done

# Keep only runtime payload under /opt/retype.
rm -rf %{buildroot}/opt/retype/icons
rm -f %{buildroot}/opt/retype/70-retype.rules \
      %{buildroot}/opt/retype/retype.service \
      %{buildroot}/opt/retype/retype-ui.service \
      %{buildroot}/opt/retype/retype.desktop \
      %{buildroot}/opt/retype/LICENSE

%post
# Activate udev permissions immediately (no reboot or logout needed).
if [ -x /usr/bin/udevadm ]; then
    /usr/bin/udevadm control --reload-rules >/dev/null 2>&1 || :
    /usr/bin/udevadm trigger --subsystem-match=input --action=change >/dev/null 2>&1 || :
    /usr/bin/udevadm trigger --subsystem-match=misc --sysname-match=uinput --action=change >/dev/null 2>&1 || :
fi

# Enable both user services for every desktop login.
if [ -x /usr/bin/systemctl ]; then
    /usr/bin/systemctl --global enable retype.service retype-ui.service >/dev/null 2>&1 || :
fi

# Start/restart immediately for the invoking desktop user when a session bus exists.
TARGET_USER="${SUDO_USER:-}"
if [ -z "$TARGET_USER" ] || [ "$TARGET_USER" = "root" ]; then
    TARGET_USER="$(/usr/bin/loginctl list-sessions --no-legend 2>/dev/null | awk '$3 != "root" {print $3; exit}')"
fi
if [ -n "$TARGET_USER" ] && [ "$TARGET_USER" != "root" ]; then
    TARGET_UID="$(/usr/bin/id -u "$TARGET_USER" 2>/dev/null || :)"
    if [ -n "$TARGET_UID" ] && [ -d "/run/user/$TARGET_UID" ]; then
        /usr/sbin/runuser -u "$TARGET_USER" -- env \
            XDG_RUNTIME_DIR="/run/user/$TARGET_UID" \
            DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$TARGET_UID/bus" \
            /usr/bin/systemctl --user daemon-reload >/dev/null 2>&1 || :
        /usr/sbin/runuser -u "$TARGET_USER" -- env \
            XDG_RUNTIME_DIR="/run/user/$TARGET_UID" \
            DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$TARGET_UID/bus" \
            /usr/bin/systemctl --user restart retype.service retype-ui.service >/dev/null 2>&1 || :

        # GNOME needs the AppIndicator extension to display StatusNotifier tray icons.
        # Enable it for this user (it takes effect on next login if the shell has not
        # scanned the newly installed extension yet).
        if [ -x /usr/bin/gsettings ] && [ -f /usr/share/glib-2.0/schemas/org.gnome.shell.gschema.xml ]; then
            CUR_EXT="$(/usr/sbin/runuser -u "$TARGET_USER" -- env \
                XDG_RUNTIME_DIR="/run/user/$TARGET_UID" \
                DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$TARGET_UID/bus" \
                /usr/bin/gsettings get org.gnome.shell enabled-extensions 2>/dev/null || :)"
            NEW_EXT=""
            case "$CUR_EXT" in
                *appindicatorsupport@rgcjonas.gmail.com*) ;;
                ""|"[]"|"@as []") NEW_EXT="['appindicatorsupport@rgcjonas.gmail.com']" ;;
                *) NEW_EXT="${CUR_EXT%]}, 'appindicatorsupport@rgcjonas.gmail.com']" ;;
            esac
            if [ -n "$NEW_EXT" ]; then
                /usr/sbin/runuser -u "$TARGET_USER" -- env \
                    XDG_RUNTIME_DIR="/run/user/$TARGET_UID" \
                    DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$TARGET_UID/bus" \
                    /usr/bin/gsettings set org.gnome.shell enabled-extensions "$NEW_EXT" >/dev/null 2>&1 || :
            fi
            if [ -x /usr/bin/gnome-extensions ]; then
                /usr/sbin/runuser -u "$TARGET_USER" -- env \
                    XDG_RUNTIME_DIR="/run/user/$TARGET_UID" \
                    DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$TARGET_UID/bus" \
                    /usr/bin/gnome-extensions enable appindicatorsupport@rgcjonas.gmail.com >/dev/null 2>&1 || :
            fi
        fi
    fi
fi

if [ -x /usr/bin/gtk-update-icon-cache ] && [ -d /usr/share/icons/hicolor ]; then
    /usr/bin/gtk-update-icon-cache -q /usr/share/icons/hicolor >/dev/null 2>&1 || :
fi
if [ -x /usr/bin/update-desktop-database ] && [ -d /usr/share/applications ]; then
    /usr/bin/update-desktop-database -q /usr/share/applications >/dev/null 2>&1 || :
fi

%preun
if [ "$1" -eq 0 ]; then
    TARGET_USER="${SUDO_USER:-}"
    if [ -z "$TARGET_USER" ] || [ "$TARGET_USER" = "root" ]; then
        TARGET_USER="$(/usr/bin/loginctl list-sessions --no-legend 2>/dev/null | awk '$3 != "root" {print $3; exit}')"
    fi
    if [ -n "$TARGET_USER" ] && [ "$TARGET_USER" != "root" ]; then
        TARGET_UID="$(/usr/bin/id -u "$TARGET_USER" 2>/dev/null || :)"
        if [ -n "$TARGET_UID" ] && [ -d "/run/user/$TARGET_UID" ]; then
            /usr/sbin/runuser -u "$TARGET_USER" -- env \
                XDG_RUNTIME_DIR="/run/user/$TARGET_UID" \
                DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$TARGET_UID/bus" \
                /usr/bin/systemctl --user disable --now retype.service retype-ui.service >/dev/null 2>&1 || :
        fi
    fi
fi

%postun
if [ "$1" -eq 0 ]; then
    if [ -x /usr/bin/systemctl ]; then
        /usr/bin/systemctl --global disable retype.service retype-ui.service >/dev/null 2>&1 || :
    fi
    if [ -x /usr/bin/udevadm ]; then
        /usr/bin/udevadm control --reload-rules >/dev/null 2>&1 || :
    fi
    if [ -x /usr/bin/gtk-update-icon-cache ] && [ -d /usr/share/icons/hicolor ]; then
        /usr/bin/gtk-update-icon-cache -q /usr/share/icons/hicolor >/dev/null 2>&1 || :
    fi
fi

%files
/opt/retype
%{_bindir}/retype
%{_udevrulesdir}/70-retype.rules
%{_userunitdir}/retype.service
%{_userunitdir}/retype-ui.service
%{_datadir}/applications/retype.desktop
%{_datadir}/icons/hicolor/128x128/apps/retype.png
%{_datadir}/icons/hicolor/256x256/apps/retype.png
%{_datadir}/icons/hicolor/512x512/apps/retype.png
%license %{_datadir}/licenses/retype/LICENSE

%changelog
* Sat Dec 19 2026 Retype contributors <retype@pupontech.dev> - %{retype_version}-1
- Add Cotabby-styled GTK4 dashboard, live correction popups, correction counters, and Fedora packaging.
