using System;
using System.Collections.Generic;
using Godot;

namespace SpireLens.Ui;

public sealed partial class LensHud
{
    // ----------------------------------------------------------------------- Scale Registration & Live Scaling
    // IMPORTANT: Only persistent static controls register in _fontRegs/_minSizeRegs/_padRegs.
    // Dynamically rebuilt cards read _scale directly on build and re-render on ApplyUiScale() -> zero leaks!

    private void RegFont(Control c, int basePx, bool bold)
    {
        _fontRegs.Add(new FontReg(c, basePx, bold));
        ApplyFont(c, bold, FS(basePx));
    }

    private void RegMinSize(Control c, float baseW, float baseH)
    {
        _minSizeRegs.Add(new MinSizeReg(c, baseW, baseH));
        c.CustomMinimumSize = new Vector2(baseW * _scale, baseH * _scale);
    }

    private string BuildScaleLabel()
    {
        if (_scale <= 0.94f) return "0.9x";
        if (_scale <= 1.07f) return "1.0x";
        if (_scale <= 1.22f) return "1.15x";
        return "1.3x";
    }

    private void CycleScale()
    {
        int nextIdx = 1;
        for (int i = 0; i < ScalePresets.Length; i++)
        {
            if (ScalePresets[i] > _scale + 0.04f)
            {
                nextIdx = i;
                break;
            }
            if (i == ScalePresets.Length - 1)
            {
                nextIdx = 0;
            }
        }
        _scale = ScalePresets[nextIdx];
        _cfg.HudScale = _scale;
        _cfg.Save(_configPath);
        ApplyUiScale();
        ScaleChanged?.Invoke(_scale);
    }

    private void ApplyUiScale()
    {
        for (int i = 0; i < _fontRegs.Count; i++)
        {
            FontReg r = _fontRegs[i];
            if (GodotObject.IsInstanceValid(r.Ctrl))
                ApplyFont(r.Ctrl, r.Bold, FS(r.BasePx));
        }
        for (int i = 0; i < _minSizeRegs.Count; i++)
        {
            MinSizeReg r = _minSizeRegs[i];
            if (GodotObject.IsInstanceValid(r.Ctrl))
                r.Ctrl.CustomMinimumSize = new Vector2(r.BaseW * _scale, r.BaseH * _scale);
        }
        for (int i = 0; i < _padRegs.Count; i++)
        {
            PadReg p = _padRegs[i];
            p.Box.ContentMarginLeft = p.Box.ContentMarginRight = p.PadH * _scale;
            p.Box.ContentMarginTop = p.Box.ContentMarginBottom = p.PadV * _scale;
            if (p.Radius > 0) p.Box.SetCornerRadiusAll((int)(p.Radius * _scale));
        }
        _scaleBtn.Text = BuildScaleLabel();
        if (_lastReply != null && !_isIdle) ScheduleRender();
        else FitPanelSize();
    }

    private static void ApplyFont(Control c, bool bold, int size)
    {
        Font? f = bold ? (BoldFont ?? BodyFont) : BodyFont;
        if (f != null) c.AddThemeFontOverride("font", f);
        c.AddThemeFontSizeOverride("font_size", size);
    }

    // Immediate RemoveChild before QueueFree guarantees Godot layout sizing drops old nodes on the same frame.
    // Callers run outside signal dispatch via ScheduleRender() + _isRendering guard.
    private static void ClearChildren(Node parent)
    {
        if (!GodotObject.IsInstanceValid(parent)) return;
        for (int i = parent.GetChildCount() - 1; i >= 0; i--)
        {
            Node child = parent.GetChild(i);
            if (!GodotObject.IsInstanceValid(child)) continue;
            parent.RemoveChild(child);
            child.QueueFree();
        }
    }

    // ----------------------------------------------------------------------- Persistent Header & Tab Controls

    private Button MakeExpandToggleButton(out StyleBoxFlat normalBox, out StyleBoxFlat hoverBox)
    {
        Button btn = new Button
        {
            Text = T("详情▾", "More▾"),
            FocusMode = Control.FocusModeEnum.None,
        };
        RegFont(btn, SubFs, bold: true);
        RegMinSize(btn, 62f, 26f);

        normalBox = new StyleBoxFlat
        {
            BgColor = new Color(Gold, 0.94f),
            BorderColor = Gold,
        };
        normalBox.SetBorderWidthAll(1);
        normalBox.SetCornerRadiusAll((int)(5 * _scale));
        normalBox.ContentMarginLeft = normalBox.ContentMarginRight = 7f * _scale;
        normalBox.ContentMarginTop = normalBox.ContentMarginBottom = 2f * _scale;
        _padRegs.Add(new PadReg(normalBox, 7f, 2f, 5));

        hoverBox = (StyleBoxFlat)normalBox.Duplicate();
        hoverBox.BgColor = new Color(0.98f, 0.83f, 0.50f, 0.98f);
        hoverBox.BorderColor = Cream;
        _padRegs.Add(new PadReg(hoverBox, 7f, 2f, 5));

        btn.AddThemeStyleboxOverride("normal", normalBox);
        btn.AddThemeStyleboxOverride("hover", hoverBox);
        btn.AddThemeStyleboxOverride("pressed", hoverBox);
        return btn;
    }

    private Button MakeCorePillButton(
        string text,
        Color borderAccent,
        HorizontalAlignment align,
        int baseFs,
        out StyleBoxFlat styleBox,
        float minHeight = 32f)
    {
        Button btn = new Button
        {
            Text = text,
            FocusMode = Control.FocusModeEnum.None,
            Alignment = align,
            AutowrapMode = TextServer.AutowrapMode.WordSmart,
            ClipText = false,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        RegFont(btn, baseFs, bold: true);
        RegMinSize(btn, 0f, minHeight);

        styleBox = new StyleBoxFlat
        {
            BgColor = new Color(0.082f, 0.098f, 0.130f, 0.96f),
            BorderColor = new Color(borderAccent, 0.65f),
            BorderWidthLeft = 3,
            BorderWidthTop = 1,
            BorderWidthRight = 1,
            BorderWidthBottom = 1,
        };
        styleBox.SetCornerRadiusAll((int)(6 * _scale));
        styleBox.ContentMarginLeft = styleBox.ContentMarginRight = 9f * _scale;
        styleBox.ContentMarginTop = styleBox.ContentMarginBottom = 5f * _scale;
        _padRegs.Add(new PadReg(styleBox, 9f, 5f, 6));

        StyleBoxFlat hov = (StyleBoxFlat)styleBox.Duplicate();
        hov.BgColor = new Color(0.13f, 0.15f, 0.20f, 0.98f);
        hov.BorderColor = Gold;
        _padRegs.Add(new PadReg(hov, 9f, 5f, 6));

        btn.AddThemeStyleboxOverride("normal", styleBox);
        btn.AddThemeStyleboxOverride("hover", hov);
        btn.AddThemeStyleboxOverride("pressed", hov);
        btn.AddThemeColorOverride("font_color", Cream);
        btn.AddThemeColorOverride("font_hover_color", Cream);
        btn.AddThemeColorOverride("font_pressed_color", Gold);
        return btn;
    }

    private Button MakeHeaderButton(string text, string tooltip, Color fg, int minW = 0)
    {
        Button btn = new Button
        {
            Text = text,
            TooltipText = tooltip,
            FocusMode = Control.FocusModeEnum.None,
        };
        RegMinSize(btn, minW, 26f);
        RegFont(btn, SubFs, bold: true);
        btn.AddThemeColorOverride("font_color", fg);
        btn.AddThemeColorOverride("font_hover_color", Cream);
        btn.AddThemeColorOverride("font_pressed_color", Gold);

        StyleBoxFlat normal = new StyleBoxFlat
        {
            BgColor = new Color(0.14f, 0.13f, 0.11f, 0.92f),
            BorderColor = new Color(GoldDim, 0.74f),
        };
        normal.SetBorderWidthAll(1);
        normal.SetCornerRadiusAll((int)(5 * _scale));
        normal.ContentMarginLeft = normal.ContentMarginRight = 6f * _scale;
        normal.ContentMarginTop = normal.ContentMarginBottom = 2f * _scale;
        _padRegs.Add(new PadReg(normal, 6f, 2f, 5));

        StyleBoxFlat hover = (StyleBoxFlat)normal.Duplicate();
        hover.BgColor = new Color(0.22f, 0.19f, 0.13f, 0.96f);
        hover.BorderColor = Gold;
        _padRegs.Add(new PadReg(hover, 6f, 2f, 5));

        btn.AddThemeStyleboxOverride("normal", normal);
        btn.AddThemeStyleboxOverride("hover", hover);
        btn.AddThemeStyleboxOverride("pressed", hover);
        return btn;
    }

    private Button MakeTabPillButton(string text, out StyleBoxFlat normalBox)
    {
        Button btn = new Button
        {
            Text = text,
            FocusMode = Control.FocusModeEnum.None,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        RegMinSize(btn, 0f, 28f);
        RegFont(btn, SubFs, bold: true);

        normalBox = new StyleBoxFlat
        {
            BgColor = new Color(0.080f, 0.090f, 0.118f, 0.94f),
            BorderColor = new Color(GoldDim, 0.45f),
        };
        normalBox.SetBorderWidthAll(1);
        normalBox.SetCornerRadiusAll((int)(5 * _scale));
        normalBox.ContentMarginLeft = normalBox.ContentMarginRight = 6f * _scale;
        normalBox.ContentMarginTop = normalBox.ContentMarginBottom = 3f * _scale;
        _padRegs.Add(new PadReg(normalBox, 6f, 3f, 5));

        StyleBoxFlat hov = (StyleBoxFlat)normalBox.Duplicate();
        hov.BgColor = new Color(0.16f, 0.14f, 0.10f, 0.96f);
        hov.BorderColor = Gold;
        _padRegs.Add(new PadReg(hov, 6f, 3f, 5));

        btn.AddThemeStyleboxOverride("normal", normalBox);
        btn.AddThemeStyleboxOverride("hover", hov);
        btn.AddThemeStyleboxOverride("pressed", hov);
        btn.AddThemeColorOverride("font_color", Muted);
        btn.AddThemeColorOverride("font_hover_color", Cream);
        return btn;
    }

    // ----------------------------------------------------------------------- Zero-Leak Dynamic Visual Widgets

    private PanelContainer MakeDynCard(
        Color bg,
        Color borderColor,
        int leftAccentW = 1,
        float padH = 8f,
        float padV = 6f,
        int radius = 6)
    {
        PanelContainer p = new PanelContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Pass,
        };
        StyleBoxFlat sb = new StyleBoxFlat
        {
            BgColor = bg,
            BorderColor = borderColor,
            BorderWidthLeft = leftAccentW,
            BorderWidthTop = 1,
            BorderWidthRight = 1,
            BorderWidthBottom = 1,
        };
        sb.SetCornerRadiusAll((int)(radius * _scale));
        sb.ContentMarginLeft = (padH + (leftAccentW > 1 ? 1f : 0f)) * _scale;
        sb.ContentMarginRight = padH * _scale;
        sb.ContentMarginTop = sb.ContentMarginBottom = padV * _scale;
        p.AddThemeStyleboxOverride("panel", sb);
        return p;
    }

    private Label MakeDynLabel(
        string text,
        Color color,
        int baseFs = BodyFs,
        bool bold = false,
        bool wrap = true,
        HorizontalAlignment align = HorizontalAlignment.Left)
    {
        Label lbl = new Label
        {
            Text = text,
            HorizontalAlignment = align,
            AutowrapMode = wrap ? TextServer.AutowrapMode.WordSmart : TextServer.AutowrapMode.Off,
            ClipText = false,
            SizeFlagsHorizontal = wrap ? Control.SizeFlags.ExpandFill : Control.SizeFlags.ShrinkBegin,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        ApplyFont(lbl, bold, FS(baseFs));
        lbl.AddThemeColorOverride("font_color", color);
        return lbl;
    }

    private RichTextLabel MakeDynRich(string bbcode, int baseFs = SubFs)
    {
        RichTextLabel rtb = new RichTextLabel
        {
            BbcodeEnabled = true,
            FitContent = true,
            ScrollActive = false,
            AutowrapMode = TextServer.AutowrapMode.WordSmart,
            SelectionEnabled = false,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            Text = bbcode,
        };
        if (BodyFont != null) rtb.AddThemeFontOverride("normal_font", BodyFont);
        if (BoldFont != null) rtb.AddThemeFontOverride("bold_font", BoldFont);
        int sz = FS(baseFs);
        rtb.AddThemeFontSizeOverride("normal_font_size", sz);
        rtb.AddThemeFontSizeOverride("bold_font_size", sz);
        rtb.AddThemeColorOverride("default_color", Cream);
        return rtb;
    }

    private Label MakeBadge(string text, Color fg, Color? bg = null, int baseFs = MicroFs, bool bold = true)
    {
        Label lbl = new Label
        {
            Text = text,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        ApplyFont(lbl, bold, FS(baseFs));
        lbl.AddThemeColorOverride("font_color", fg);
        StyleBoxFlat sb = new StyleBoxFlat
        {
            BgColor = bg ?? new Color(fg.R * 0.25f, fg.G * 0.25f, fg.B * 0.25f, 0.88f),
            BorderColor = new Color(fg, 0.55f),
        };
        sb.SetBorderWidthAll(1);
        sb.SetCornerRadiusAll((int)(4 * _scale));
        sb.ContentMarginLeft = sb.ContentMarginRight = 5f * _scale;
        sb.ContentMarginTop = sb.ContentMarginBottom = 1f * _scale;
        lbl.AddThemeStyleboxOverride("normal", sb);
        return lbl;
    }

    private Panel MakeMeterBar(float fraction, Color fillColor, float baseHeight = 7f, Color? trackColor = null)
    {
        Panel track = new Panel
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            CustomMinimumSize = new Vector2(24f * _scale, baseHeight * _scale),
            ClipContents = true,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        StyleBoxFlat tb = new StyleBoxFlat { BgColor = trackColor ?? TrackBg };
        tb.SetCornerRadiusAll((int)Math.Max(2f, baseHeight * 0.45f * _scale));
        track.AddThemeStyleboxOverride("panel", tb);

        ColorRect fill = new ColorRect
        {
            Color = fillColor,
            AnchorLeft = 0f,
            AnchorTop = 0f,
            AnchorBottom = 1f,
            AnchorRight = Math.Clamp(fraction, 0.0f, 1.0f),
            OffsetLeft = 0f,
            OffsetTop = 0f,
            OffsetRight = 0f,
            OffsetBottom = 0f,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        track.AddChild(fill);
        return track;
    }

    // Dual-layer HP impact gauge: shows worst-case floor (amber/red) & expected remaining HP (green/gold) vs current HP.
    private Panel MakeHpImpactBar(float curFrac, float expFrac, float worstFrac, Color expColor, float baseHeight = 9f)
    {
        Panel track = new Panel
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            CustomMinimumSize = new Vector2(40f * _scale, baseHeight * _scale),
            ClipContents = true,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        StyleBoxFlat tb = new StyleBoxFlat { BgColor = TrackBg };
        tb.SetCornerRadiusAll((int)(4 * _scale));
        track.AddThemeStyleboxOverride("panel", tb);

        // Current HP faint ghost bar
        ColorRect curRect = new ColorRect
        {
            Color = new Color(0.45f, 0.48f, 0.54f, 0.40f),
            AnchorLeft = 0f, AnchorTop = 0f, AnchorBottom = 1f,
            AnchorRight = Math.Clamp(curFrac, 0f, 1f),
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        track.AddChild(curRect);

        // Expected surviving HP bar
        ColorRect expRect = new ColorRect
        {
            Color = new Color(expColor, 0.88f),
            AnchorLeft = 0f, AnchorTop = 0f, AnchorBottom = 1f,
            AnchorRight = Math.Clamp(expFrac, 0f, 1f),
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        track.AddChild(expRect);

        // Survivor loss p90 reference brighter inner core
        if (worstFrac >= 0f && worstFrac < expFrac - 0.01f)
        {
            ColorRect worstRect = new ColorRect
            {
                Color = new Color(0.95f, 0.95f, 0.95f, 0.25f),
                AnchorLeft = Math.Clamp(worstFrac, 0f, 1f),
                AnchorTop = 0f, AnchorBottom = 1f,
                AnchorRight = Math.Clamp(expFrac, 0f, 1f),
                MouseFilter = Control.MouseFilterEnum.Ignore,
            };
            track.AddChild(worstRect);
        }
        return track;
    }

    private PanelContainer MakeKpiTile(string label, string value, Color valColor, string? sub = null, Color? subColor = null, Color? accent = null)
    {
        Color border = accent ?? new Color(valColor, 0.45f);
        PanelContainer tile = MakeDynCard(TileBg, border, leftAccentW: 1, padH: 5f, padV: 4f, radius: 5);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", (int)(1 * _scale));
        tile.AddChild(vb);

        Label lbl = MakeDynLabel(label, Muted, MicroFs, bold: false, wrap: false, align: HorizontalAlignment.Center);
        lbl.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        vb.AddChild(lbl);

        Label val = MakeDynLabel(value, valColor, KpiFs, bold: true, wrap: false, align: HorizontalAlignment.Center);
        val.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        vb.AddChild(val);

        if (!string.IsNullOrWhiteSpace(sub))
        {
            Label subLbl = MakeDynLabel(sub, subColor ?? Muted, MicroFs, bold: false, wrap: false, align: HorizontalAlignment.Center);
            subLbl.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
            vb.AddChild(subLbl);
        }
        return tile;
    }

    private HBoxContainer MakeSectionHeaderRow(string title, Color titleColor, string? rightBadge = null, Color? badgeColor = null)
    {
        HBoxContainer row = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        row.AddThemeConstantOverride("separation", (int)(5 * _scale));
        Label t = MakeDynLabel(title, titleColor, BodyFs, bold: true, wrap: true);
        row.AddChild(t);
        if (!string.IsNullOrWhiteSpace(rightBadge))
        {
            row.AddChild(MakeBadge(rightBadge, badgeColor ?? titleColor));
        }
        return row;
    }

    private Button MakeDynActionButton(string text, Color fg, Color border, bool disabled = false)
    {
        Button btn = new Button
        {
            Text = text,
            Disabled = disabled,
            FocusMode = Control.FocusModeEnum.None,
            MouseFilter = Control.MouseFilterEnum.Pass,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
        };
        ApplyFont(btn, bold: true, FS(MicroFs));
        btn.AddThemeColorOverride("font_color", fg);
        btn.AddThemeColorOverride("font_hover_color", Cream);
        btn.AddThemeColorOverride("font_disabled_color", new Color(Muted, 0.50f));
        StyleBoxFlat norm = new StyleBoxFlat
        {
            BgColor = new Color(0.13f, 0.14f, 0.18f, 0.94f),
            BorderColor = new Color(border, 0.60f),
        };
        norm.SetBorderWidthAll(1);
        norm.SetCornerRadiusAll((int)(4 * _scale));
        norm.ContentMarginLeft = norm.ContentMarginRight = 6f * _scale;
        norm.ContentMarginTop = norm.ContentMarginBottom = 2f * _scale;
        StyleBoxFlat hov = (StyleBoxFlat)norm.Duplicate();
        hov.BgColor = new Color(0.20f, 0.19f, 0.14f, 0.98f);
        hov.BorderColor = Gold;
        btn.AddThemeStyleboxOverride("normal", norm);
        btn.AddThemeStyleboxOverride("hover", hov);
        btn.AddThemeStyleboxOverride("pressed", hov);
        btn.AddThemeStyleboxOverride("disabled", norm);
        return btn;
    }

    private void StyleScrollContainer(ScrollContainer sc)
    {
        StyleBoxFlat grabber = new StyleBoxFlat { BgColor = new Color(GoldDim, 0.72f) };
        grabber.SetCornerRadiusAll(3);
        StyleBoxFlat grabberHov = new StyleBoxFlat { BgColor = new Color(Gold, 0.90f) };
        grabberHov.SetCornerRadiusAll(3);
        StyleBoxFlat track = new StyleBoxFlat { BgColor = new Color(0.05f, 0.06f, 0.08f, 0.60f) };
        track.SetCornerRadiusAll(3);

        VScrollBar vbar = sc.GetVScrollBar();
        if (GodotObject.IsInstanceValid(vbar))
        {
            vbar.CustomMinimumSize = new Vector2(6f * _scale, 0f);
            vbar.AddThemeStyleboxOverride("grabber", grabber);
            vbar.AddThemeStyleboxOverride("grabber_highlight", grabberHov);
            vbar.AddThemeStyleboxOverride("grabber_pressed", grabberHov);
            vbar.AddThemeStyleboxOverride("scroll", track);
        }
    }
}
