using Godot;

namespace SpireTrace.Ui;

/// <summary>
/// Ultra-minimal, click-through single-line corner badge showing local recording status and hotkeys.
/// Never intercepts mouse or keyboard input; can be toggled completely off via F8.
/// </summary>
public sealed class StatusBadge
{
    public static Font? BodyFont;

    private readonly CanvasLayer _layer;
    private readonly PanelContainer _panel;
    private readonly Label _label;
    private string _baseText = "";
    private string _toastText = "";
    private long _toastUntilMs;
    private bool _visible;

    public StatusBadge(Node uiRoot, bool startVisible, string toggleKey, string openKey)
    {
        _visible = startVisible;

        _layer = new CanvasLayer { Layer = 95, Name = "SpireTraceBadgeLayer" };
        uiRoot.AddChild(_layer);

        _panel = new PanelContainer
        {
            Name = "SpireTraceBadgePanel",
            MouseFilter = Control.MouseFilterEnum.Ignore,
            Visible = startVisible,
        };
        _panel.SetAnchorsPreset(Control.LayoutPreset.TopRight);
        _panel.GrowHorizontal = Control.GrowDirection.Begin;
        _panel.OffsetTop = 10f;
        _panel.OffsetRight = -14f;

        StyleBoxFlat bg = new StyleBoxFlat
        {
            BgColor = new Color(0.06f, 0.08f, 0.11f, 0.72f),
            BorderColor = new Color(0.28f, 0.65f, 0.48f, 0.55f),
            BorderWidthLeft = 1,
            BorderWidthTop = 1,
            BorderWidthRight = 1,
            BorderWidthBottom = 1,
            CornerRadiusTopLeft = 6,
            CornerRadiusTopRight = 6,
            CornerRadiusBottomLeft = 6,
            CornerRadiusBottomRight = 6,
            ContentMarginLeft = 10,
            ContentMarginRight = 10,
            ContentMarginTop = 4,
            ContentMarginBottom = 4,
        };
        _panel.AddThemeStyleboxOverride("panel", bg);

        _label = new Label
        {
            MouseFilter = Control.MouseFilterEnum.Ignore,
            Text = $"○ SpireTrace · {openKey} / {toggleKey}",
        };
        _label.AddThemeColorOverride("font_color", new Color(0.88f, 0.95f, 0.90f, 0.95f));
        _label.AddThemeFontSizeOverride("font_size", 13);
        if (BodyFont != null)
        {
            _label.AddThemeFontOverride("font", BodyFont);
        }

        _panel.AddChild(_label);
        _layer.AddChild(_panel);
    }

    public void SetVisible(bool visible)
    {
        _visible = visible;
        _panel.Visible = visible || !string.IsNullOrEmpty(_toastText);
    }

    public void SetStatus(string text)
    {
        _baseText = text;
        if (string.IsNullOrEmpty(_toastText))
        {
            _label.Text = _baseText;
        }
    }

    public void ShowToast(string text, long durationMs = 3500)
    {
        _toastText = "✓ " + text;
        _toastUntilMs = (long)Time.GetTicksMsec() + durationMs;
        _label.Text = _toastText;
        _panel.Visible = true;
    }

    public void Tick(long _)
    {
        if (string.IsNullOrEmpty(_toastText)) return;
        if ((long)Time.GetTicksMsec() >= _toastUntilMs)
        {
            _toastText = "";
            _label.Text = _baseText;
            _panel.Visible = _visible;
        }
    }
}
