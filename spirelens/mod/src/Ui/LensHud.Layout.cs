using System;
using Godot;
using SpireLens.Decisions;

namespace SpireLens.Ui;

public sealed partial class LensHud
{
    // ----------------------------------------------------------------------- Public Controls & State

    private Vector2 _viewportSize;

    public void ToggleExpand()
    {
        if (_isIdle)
            return;
        _expanded = !_expanded;
        _cfg.StartExpanded = _expanded;
        _cfg.Save(_configPath);
        UpdateHeaderChromeVisuals();
        ScheduleRender();
    }

    public void ToggleMinimalMode()
    {
        if (_minimal)
        {
            _minimal = false;
            _expanded = false;
        }
        else
        {
            _minimal = true;
            _expanded = false;
        }
        _cfg.MinimalMode = _minimal;
        _cfg.StartExpanded = _expanded;
        _cfg.Save(_configPath);
        UpdateHeaderChromeVisuals();
        if (_isIdle) RenderIdleState();
        else ScheduleRender();
    }

    private void OpenExpandedTab(int tabIdx)
    {
        if (_isIdle)
            return;
        bool alreadyOpen = _expanded && _activeTab == tabIdx;
        if (alreadyOpen)
        {
            _expanded = false;
        }
        else
        {
            _expanded = true;
            _activeTab = Math.Clamp(tabIdx, 0, 3);
            _userPickedTab = true;
            _detailScroll.ScrollVertical = 0;
        }
        _cfg.StartExpanded = _expanded;
        _cfg.Save(_configPath);
        UpdateHeaderChromeVisuals();
        ScheduleRender();
    }

    private void SelectTab(int tabIdx, bool userInitiated)
    {
        int clamped = Math.Clamp(tabIdx, 0, 3);
        if (_activeTab == clamped && _expanded) return;
        _activeTab = clamped;
        if (userInitiated) _userPickedTab = true;
        _detailScroll.ScrollVertical = 0;
        if (_lastReply != null && !_isIdle) ScheduleRender();
        else UpdateTabBarVisuals();
    }

    public void TickLayout()
    {
        if (_disposed || !_layer.Visible || !GodotObject.IsInstanceValid(_panel)) return;
        if (_panel.GetViewportRect().Size != _viewportSize) _pendingRefitFrames = 3;
        if (_pendingRefitFrames <= 0 || _disposed) return;
        _pendingRefitFrames--;
        ApplyPanelSizeImmediate();
    }

    private void UpdateTabBarVisuals()
    {
        string[] labels =
        {
            T("决策·消融", "Decision"),
            T("遭遇体检", "Radar"),
            T("路线推演", "Routes"),
            T("心愿·牌组", "Deck·Wish"),
        };
        for (int i = 0; i < 4; i++)
        {
            bool active = i == _activeTab;
            _tabBtns[i].Text = labels[i];
            _tabBtnStyles[i].BgColor = active
                ? new Color(0.18f, 0.155f, 0.105f, 0.98f)
                : new Color(0.075f, 0.085f, 0.112f, 0.92f);
            _tabBtnStyles[i].BorderColor = active ? Gold : new Color(GoldDim, 0.42f);
            _tabBtnStyles[i].BorderWidthBottom = active ? 2 : 1;
            _tabBtns[i].AddThemeColorOverride("font_color", active ? Gold : Muted);
        }
    }

    private void UpdateExpandButtonVisual()
    {
        _expandBtn.Visible = !_isIdle;
        if (!_isIdle && _expanded)
        {
            _expandBtn.Text = T("收起▴", "Less▴");
            _expandBtnNorm.BgColor = new Color(0.15f, 0.14f, 0.11f, 0.94f);
            _expandBtnNorm.BorderColor = Gold;
            _expandBtnHover.BgColor = new Color(0.24f, 0.20f, 0.14f, 0.96f);
            _expandBtn.AddThemeColorOverride("font_color", Gold);
            _expandBtn.AddThemeColorOverride("font_hover_color", Cream);
        }
        else
        {
            _expandBtn.Text = T("详情▾", "More▾");
            _expandBtnNorm.BgColor = new Color(Gold, 0.94f);
            _expandBtnNorm.BorderColor = Gold;
            _expandBtnHover.BgColor = new Color(0.98f, 0.83f, 0.50f, 0.98f);
            _expandBtn.AddThemeColorOverride("font_color", DarkInk);
            _expandBtn.AddThemeColorOverride("font_hover_color", DarkInk);
        }
        _expandBtn.TooltipText = T($"展开/收起可视化详情页 ({_cfg.ToggleExpandKey})", $"Toggle visual detail dashboard ({_cfg.ToggleExpandKey})");
    }

    private void UpdateHeaderChromeVisuals()
    {
        bool minActive = IsMinimalActive;
        _titleLbl.Text = minActive ? "Lens" : $"Lens {Entry.Version}";
        _highlightBtn.Visible = _cfg.EnableInWorldOverlays && !minActive;
        _scaleBtn.Visible = !minActive;
        _langBtn.Visible = !minActive;

        string minKeyHint = string.IsNullOrWhiteSpace(_cfg.ToggleMinimalKey)
            || _cfg.ToggleMinimalKey.Equals("None", StringComparison.OrdinalIgnoreCase)
            ? ""
            : $" ({_cfg.ToggleMinimalKey})";
        if (_minimal)
        {
            _minimalBtn.Text = T("标准", "Std");
            _minimalBtn.AddThemeColorOverride("font_color", Cyan);
            _minimalBtn.TooltipText = T($"切换回标准紧凑面板{minKeyHint}", $"Switch to standard compact HUD{minKeyHint}");
        }
        else
        {
            _minimalBtn.Text = T("极简", "Mini");
            _minimalBtn.AddThemeColorOverride("font_color", Gold);
            _minimalBtn.TooltipText = T($"切换到超级极简面板{minKeyHint}", $"Switch to super-minimal HUD{minKeyHint}");
        }
        UpdateExpandButtonVisual();
    }

    public void SetHighlightState(bool on)
    {
        _highlightsOn = on;
        _highlightBtn.Visible = _cfg.EnableInWorldOverlays && !IsMinimalActive;
        _highlightBtn.Text = on ? T("高✓", "G✓") : T("高✕", "G✕");
        _highlightBtn.AddThemeColorOverride("font_color", on ? Gold : Muted);
    }

    public void ApplyLanguage()
    {
        string hlHintZh = _cfg.EnableInWorldOverlays ? $" · {_cfg.ToggleHighlightKey} 高亮" : "";
        string hlHintEn = _cfg.EnableInWorldOverlays ? $" · {_cfg.ToggleHighlightKey} Overlays" : "";
        _titleLbl.TooltipText = T(
            $"SpireLens v{Entry.Version} — 自由拖动移动，双击展开；{_cfg.ToggleKey} 隐藏/显示 · {_cfg.ToggleExpandKey} 展开 · {_cfg.ToggleMinimalKey} 极简{hlHintZh} · {_cfg.ScreenshotKey} 截图",
            $"SpireLens v{Entry.Version} — Drag freely anywhere, double-click to expand; {_cfg.ToggleKey} Toggle · {_cfg.ToggleExpandKey} Expand · {_cfg.ToggleMinimalKey} Minimal{hlHintEn} · {_cfg.ScreenshotKey} Shot");
        _exportBtn.Text = T("导出考题", "Export");
        EnsureWhiteboxRecapFooterButton();
        _scaleBtn.Text = BuildScaleLabel();
        _langBtn.Text = Labels.Chinese ? "中" : "EN";
        SetHighlightState(_highlightsOn);
        UpdateHeaderChromeVisuals();
        UpdateTabBarVisuals();
        _wishQuickBtn.Text = T("心愿单", "Wishlist");
        _wishQuickBtn.TooltipText = _externalAdvisorActive && _cfg.CycleTabKey.Equals("F7", StringComparison.OrdinalIgnoreCase)
            ? T("打开本局心愿与牌组面板", "Open run wishlist & deck tab")
            : T($"打开本局心愿与牌组面板 ({_cfg.CycleTabKey})", $"Open run wishlist & deck tab ({_cfg.CycleTabKey})");
        _exportBtn.TooltipText = T("导出当前局面快照到本机", "Export this observation snapshot locally");
        _highlightBtn.TooltipText = T($"开关画面悬浮高亮 ({_cfg.ToggleHighlightKey})", $"Toggle in-world overlays ({_cfg.ToggleHighlightKey})");
        _scaleBtn.TooltipText = T("调整面板字号", "Cycle HUD scale");
        if (_lastReply != null && !_isIdle) ScheduleRender();
        else if (_isIdle) RenderIdleState();
        else FitPanelSize();
    }

    private void FitPanelSize()
    {
        if (_disposed || !GodotObject.IsInstanceValid(_panel)) return;
        _pendingRefitFrames = 4;
        ApplyPanelSizeImmediate();
        Callable.From(ApplyPanelSizeImmediate).CallDeferred();
    }

    private void ApplyPanelSizeImmediate()
    {
        if (_disposed || !GodotObject.IsInstanceValid(_layer) || !_layer.Visible || !GodotObject.IsInstanceValid(_panel))
            return;

        Vector2 vp = _panel.GetViewportRect().Size;
        if (vp.X <= 0f || vp.Y <= 0f) return;
        _viewportSize = vp;

        // Keep left-margin CARD_REWARD inside the ~490px left gutter so reward cards are NEVER blocked!
        bool onLeftCardReward = LastScreenKind == "CARD_REWARD" && _desiredPos.X < vp.X * 0.10f;
        float maxWidth = onLeftCardReward
            ? Math.Max(220f, vp.X * 0.255f - _desiredPos.X - 4f)
            : (vp.X - 12f);
        float desiredW = PredictionDisplay.ComputeDesiredPanelWidth(
            _minimal, _expanded, onLeftCardReward, _scale, MinimalPanelWidth, BasePanelWidth, ExpandedWideWidth, _isIdle);
        float width = Math.Min(desiredW, maxWidth);

        _panel.CustomMinimumSize = new Vector2(width, 0f);
        _panel.Size = new Vector2(width, _panel.Size.Y);
        RefitWrappedLabels(_rootBox);

        // Compute bounded ScrollContainer height across the full viewport (no artificial 148px top reserve!)
        float maxPanelH = Math.Max(220f, vp.Y - 24f);
        if (_expanded && _detailWrap.Visible)
        {
            float stripH = _stripWrap.GetCombinedMinimumSize().Y;
            float tabH = _tabBar.GetCombinedMinimumSize().Y;
            float footH = _detailFooter.GetCombinedMinimumSize().Y;
            float chromeH = stripH + tabH + footH + (34f * _scale);
            float availScrollH = Math.Clamp(maxPanelH - chromeH, 160f * _scale, 540f * _scale);

            float innerH = _detailInner.GetCombinedMinimumSize().Y + (10f * _scale);
            float targetScrollH = Math.Min(innerH, availScrollH);
            _detailScroll.CustomMinimumSize = new Vector2(0f, Math.Max(64f * _scale, targetScrollH));
            _detailScroll.VerticalScrollMode = innerH > availScrollH + 2f
                ? ScrollContainer.ScrollMode.Auto
                : ScrollContainer.ScrollMode.ShowNever;
        }
        else
        {
            _detailScroll.CustomMinimumSize = Vector2.Zero;
        }

        Vector2 minSz = _panel.GetCombinedMinimumSize();
        float totalW = Math.Max(width, minSz.X);
        float totalH = minSz.Y;
        _panel.Size = new Vector2(totalW, totalH);

        // Only scale down if viewport is genuinely too small even after scroll bounding.
        float fit = Math.Min(maxWidth / Math.Max(1f, totalW), maxPanelH / Math.Max(1f, totalH));
        _panel.Scale = Vector2.One * Math.Clamp(fit, 0.50f, 1.0f);
        ClampPanelToViewport();
    }

    // Wrapped labels in Godot 4 can transiently report a 1-line minimum height until laid out.
    // Walking the live tree avoids any persistent list leaks across dynamic card rebuilds.
    private void RefitWrappedLabels(Node root)
    {
        int n = root.GetChildCount();
        for (int i = 0; i < n; i++)
        {
            Node child = root.GetChild(i);
            if (child is Label lbl && lbl.AutowrapMode != TextServer.AutowrapMode.Off)
            {
                if (lbl.IsVisibleInTree() && lbl.Size.X >= 8f)
                {
                    int lines = Math.Max(1, lbl.GetLineCount());
                    int spacing = lbl.GetThemeConstant("line_spacing");
                    int h = lbl.GetLineHeight() * lines + spacing * (lines - 1) + 2;
                    float minH = MathF.Max(18f * _scale, h);
                    if (MathF.Abs(lbl.CustomMinimumSize.Y - minH) > 1f)
                        lbl.CustomMinimumSize = new Vector2(lbl.CustomMinimumSize.X, minH);
                }
            }
            if (child.GetChildCount() > 0 && child is Control ctrl && ctrl.Visible)
            {
                RefitWrappedLabels(child);
            }
        }
    }

    private void ClampPanelToViewport()
    {
        Vector2 vp = _panel.GetViewportRect().Size;
        if (vp.X <= 0f || vp.Y <= 0f) return;
        Vector2 sz = _panel.Size * _panel.Scale;
        var (x, y) = PredictionDisplay.ClampPanelPosition(
            _desiredPos.X, _desiredPos.Y, sz.X, sz.Y, vp.X, vp.Y, _scale);
        _panel.Position = new Vector2(x, y);
        if (_dragging && _headerMoved)
        {
            _desiredPos = _panel.Position;
        }
    }

    private Vector2 _headerPress;
    private bool _headerMoved;

    private void OnHeaderGuiInput(InputEvent ev)
    {
        if (ev is InputEventMouseButton mb && mb.ButtonIndex == MouseButton.Left)
        {
            if (mb.Pressed && mb.DoubleClick)
            {
                _dragging = false;
                if (_isIdle)
                {
                    if (_minimal) ToggleMinimalMode();
                }
                else
                {
                    ToggleExpand();
                }
                return;
            }
            if (mb.Pressed)
            {
                _dragging = true;
                _headerMoved = false;
                _headerPress = mb.GlobalPosition;
                _dragOffset = _panel.GlobalPosition - mb.GlobalPosition;
            }
            else if (_dragging)
            {
                _dragging = false;
                if (!_headerMoved) return;
                ClampPanelToViewport();
                _desiredPos = _panel.Position;
                _cfg.HudX = _desiredPos.X;
                _cfg.HudY = _desiredPos.Y;
                _cfg.Save(_configPath);
                FitPanelSize();
            }
        }
        else if (ev is InputEventMouseMotion mm && _dragging)
        {
            if ((mm.ButtonMask & MouseButtonMask.Left) == 0)
            {
                _dragging = false;
                return;
            }
            if (!_headerMoved && (mm.GlobalPosition - _headerPress).Length() < 4f * _scale) return;
            _headerMoved = true;
            _desiredPos = mm.GlobalPosition + _dragOffset;
            ClampPanelToViewport();
        }
    }
}
