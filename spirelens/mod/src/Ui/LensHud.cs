using System;
using System.Collections.Generic;
using System.Text.Json.Nodes;
using Godot;
using SpireLens.Decisions;

namespace SpireLens.Ui;

/// <summary>Read-only, single-screen visual HUD. Inspection/tab clicks never commit a game action.</summary>
public sealed partial class LensHud : IDisposable
{
    public static Font? BodyFont;
    public static Font? BoldFont;

    // 444px at 1.0x sits cleanly inside the ~490px left margin of 1920x1080 Card Reward screens;
    // 268px in Super-Minimal mode gives an ultra-compact 2-line pill anywhere on screen.
    private const float MinimalPanelWidth = 268f;
    private const float BasePanelWidth = 444f;
    private const float ExpandedWideWidth = 516f;
    private static readonly float[] ScalePresets = { 0.90f, 1.00f, 1.15f, 1.30f };

    // Crisp visual hierarchy (12–17px at 1.0x)
    private const int KpiFs = 17;
    private const int TitleFs = 15;
    private const int CoreFs = 15;
    private const int BodyFs = 14;
    private const int SubFs = 13;
    private const int MicroFs = 12;

    // Spire Slate (尖塔石板): restrained warm charcoal + antique gold + slate-blue palette
    private static readonly Color Gold = new Color(0.800f, 0.659f, 0.424f);        // #CCA86C
    private static readonly Color GoldDim = new Color(0.486f, 0.416f, 0.290f);     // #7C6A4A
    private static readonly Color SubtleBorder = new Color(0.808f, 0.714f, 0.541f, 0.16f);
    private static readonly Color Cream = new Color(0.925f, 0.902f, 0.855f);       // #ECE6DA
    private static readonly Color Muted = new Color(0.612f, 0.580f, 0.525f);       // #9C9486
    private static readonly Color DarkInk = new Color(0.078f, 0.075f, 0.067f);     // #141311
    private static readonly Color Good = new Color(0.424f, 0.639f, 0.471f);        // #6CA378
    private static readonly Color Mid = new Color(0.776f, 0.647f, 0.361f);         // #C6A55C
    private static readonly Color WarnOrange = new Color(0.780f, 0.525f, 0.306f);  // #C7864E
    private static readonly Color Bad = new Color(0.769f, 0.357f, 0.314f);         // #C45B50
    private static readonly Color Cyan = new Color(0.494f, 0.592f, 0.671f);        // #7E97AB (slate-blue compare accent)
    private static readonly Color MacroPurple = new Color(0.620f, 0.580f, 0.529f); // #9E9487 (warm stone accent)

    private static readonly Color PanelBg = new Color(0.078f, 0.075f, 0.067f, 0.97f);   // #141311
    private static readonly Color CardBg = new Color(0.118f, 0.110f, 0.098f, 0.96f);    // #1E1C19
    private static readonly Color CardAltBg = new Color(0.145f, 0.133f, 0.118f, 0.95f); // #25221E
    private static readonly Color TileBg = new Color(0.098f, 0.090f, 0.082f, 0.96f);    // #191715
    private static readonly Color TrackBg = new Color(0.169f, 0.157f, 0.137f, 0.92f);   // #2B2823
    private static readonly Color AlertBg = new Color(0.161f, 0.106f, 0.098f, 0.96f);   // #291B19
    private static readonly Color FlipBg = new Color(0.110f, 0.125f, 0.141f, 0.95f);    // #1C2024

    private const int TabDecision = 0;
    private const int TabRadar = 1;
    private const int TabRoutes = 2;
    private const int TabDeckWish = 3;

    private readonly struct FontReg
    {
        public readonly Control Ctrl;
        public readonly int BasePx;
        public readonly bool Bold;
        public FontReg(Control ctrl, int basePx, bool bold) { Ctrl = ctrl; BasePx = basePx; Bold = bold; }
    }

    private readonly struct MinSizeReg
    {
        public readonly Control Ctrl;
        public readonly float BaseW;
        public readonly float BaseH;
        public MinSizeReg(Control ctrl, float baseW, float baseH) { Ctrl = ctrl; BaseW = baseW; BaseH = baseH; }
    }

    private readonly struct PadReg
    {
        public readonly StyleBoxFlat Box;
        public readonly float PadH;
        public readonly float PadV;
        public readonly int Radius;
        public PadReg(StyleBoxFlat box, float padH, float padV, int radius) { Box = box; PadH = padH; PadV = padV; Radius = radius; }
    }

    private readonly Config _cfg;
    private readonly string _configPath;
    private float _scale;
    private readonly CanvasLayer _layer;
    private readonly PanelContainer _panel;
    private readonly VBoxContainer _rootBox;

    // Live UI Scale Registries (persistent static widgets ONLY -> zero leaks!)
    private readonly List<FontReg> _fontRegs = new List<FontReg>(96);
    private readonly List<MinSizeReg> _minSizeRegs = new List<MinSizeReg>(64);
    private readonly List<PadReg> _padRegs = new List<PadReg>(64);

    // ==================== 1. PERSISTENT COMPACT STRIP ====================
    private readonly VBoxContainer _stripWrap;
    private readonly PanelContainer _headerBar;
    private readonly Label _titleLbl;
    private readonly Label _statusLbl;
    private readonly Button _highlightBtn;
    private readonly Button _minimalBtn;
    private readonly Button _scaleBtn;
    private readonly Button _langBtn;
    private readonly Button _expandBtn;
    private readonly StyleBoxFlat _expandBtnNorm;
    private readonly StyleBoxFlat _expandBtnHover;

    // Super-minimal 1-2 line host (visible only in Minimal mode)
    private readonly VBoxContainer _minimalWrap;

    // Row 2: Full-width primary focus header (wrapping, zero clipping)
    private readonly Button _corePrimaryBtn;
    private readonly StyleBoxFlat _corePrimaryStyle;

    // Row 3: Dynamic compact visual cards (alerts, live combat KPI, offer cards, insight, ablation flip)
    private readonly VBoxContainer _decision;
    private readonly VBoxContainer _alertHost;
    private readonly VBoxContainer _combatHost;
    private readonly VBoxContainer _offersHost;
    private readonly VBoxContainer _insightHost;
    private readonly VBoxContainer _flipHost;

    // Row 3b: Compact 5D Deck Radar Card (left mini pentagon + right 5 bars + 1-line 首抽 strip)
    private readonly VBoxContainer _deckRadarHost;

    // Row 4: Two-column structured Elite & Boss threat mini-cards (never ellipsized!)
    private readonly HBoxContainer _threatMiniRow;

    // ==================== 2. EXPANDED VISUAL DASHBOARD ====================
    private readonly VBoxContainer _detailWrap;
    private readonly HBoxContainer _tabBar;
    private readonly Button[] _tabBtns = new Button[4];
    private readonly StyleBoxFlat[] _tabBtnStyles = new StyleBoxFlat[4];
    private readonly ScrollContainer _detailScroll;
    private readonly VBoxContainer _detailInner;
    private readonly HBoxContainer _detailFooter;
    private readonly Button _wishQuickBtn;
    private readonly Button _exportBtn;
    private readonly Label _footerMetaLbl;

    private bool _minimal;
    private bool _expanded;
    private int _activeTab = TabDecision;
    private bool _userPickedTab;
    private bool _externalAdvisorActive;
    private bool _dragging;
    private Vector2 _dragOffset;
    private Vector2 _desiredPos;
    private int _pendingRefitFrames;
    private bool _isIdle = true;
    private string _idleMessage = "";
    private bool _idlePending;
    private JsonObject? _lastReply;
    private IReadOnlyList<string>? _lastLocalLabels;
    private string? _previewKey;
    private bool _hasCounterfactuals;
    private bool _highlightsOn;
    private bool _combatOverlaySuppressed;
    private bool _isRendering;
    private bool _renderScheduled;
    private bool _disposed;
    private string? _serverVersion;

    public event Action? LanguageToggled;
    public event Action? ExportCaseRequested;
    public event Action? HighlightToggled;
    public event Action<float>? ScaleChanged;

    public bool HasCounterfactuals => _hasCounterfactuals;
    public bool IsExpanded => _expanded;
    public bool IsMinimal => _minimal;
    private bool IsMinimalActive => PredictionDisplay.ResolveHudViewMode(_minimal, _expanded, _isIdle) == PredictionDisplay.HudViewMode.Minimal;
    public string? LastScreenKind => _lastReply != null ? (Field(_lastReply, "screen_kind") is { Length: > 0 } sk ? sk : null) : null;
    public JsonNode? LastReplyClone() => _lastReply?.DeepClone();

    public void SetServerVersion(string? version) => _serverVersion = version;

    private static string T(string zh, string en) => Labels.Chinese ? zh : en;
    private int FS(int basePx) => Math.Max(11, (int)Math.Round(basePx * _scale));

    public bool Visible
    {
        get => _layer.Visible;
        set
        {
            _layer.Visible = value;
            if (value) FitPanelSize();
        }
    }

    public void SetExternalAdvisorActive(bool active)
    {
        if (_externalAdvisorActive == active) return;
        _externalAdvisorActive = active;
        ApplyLanguage();
    }

    public void SetCombatOverlaySuppressed(bool suppressed)
    {
        if (_combatOverlaySuppressed == suppressed) return;
        _combatOverlaySuppressed = suppressed;
        if (_lastReply != null && !_isIdle && LastScreenKind == "COMBAT")
            ScheduleRender();
    }

    public LensHud(Node parent, Config cfg, string configPath)
    {
        _cfg = cfg;
        _configPath = configPath;
        _scale = Math.Clamp(cfg.HudScale, 0.80f, 1.60f);
        _highlightsOn = PredictionDisplay.ShouldRenderInWorldHighlights(cfg.EnableInWorldOverlays, cfg.ShowHighlights);
        _minimal = cfg.MinimalMode;
        _expanded = cfg.StartExpanded;
        _desiredPos = new Vector2(MathF.Max(0f, cfg.HudX), MathF.Max(0f, cfg.HudY));

        _layer = new CanvasLayer
        {
            Layer = 90,
            Name = "SpireLensHud",
            Visible = cfg.StartVisible,
        };
        parent.AddChild(_layer);

        float panelW = PredictionDisplay.ComputeDesiredPanelWidth(
            _minimal, _expanded, onLeftCardReward: false, _scale, MinimalPanelWidth, BasePanelWidth, ExpandedWideWidth);
        _panel = new PanelContainer
        {
            Name = "SpireLensPanel",
            Position = _desiredPos,
            CustomMinimumSize = new Vector2(panelW, 0f),
            MouseFilter = Control.MouseFilterEnum.Stop,
        };
        StyleBoxFlat panelBox = new StyleBoxFlat
        {
            BgColor = PanelBg,
            BorderColor = new Color(GoldDim, 0.55f),
            ShadowColor = new Color(0f, 0f, 0f, 0.68f),
            ShadowSize = (int)(12 * _scale),
        };
        panelBox.SetBorderWidthAll(1);
        panelBox.SetCornerRadiusAll((int)(8 * _scale));
        panelBox.ContentMarginLeft = panelBox.ContentMarginRight = 8f * _scale;
        panelBox.ContentMarginTop = panelBox.ContentMarginBottom = 7f * _scale;
        _padRegs.Add(new PadReg(panelBox, 8f, 7f, 8));
        _panel.AddThemeStyleboxOverride("panel", panelBox);
        _layer.AddChild(_panel);

        _rootBox = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        _rootBox.AddThemeConstantOverride("separation", (int)(5 * _scale));
        _panel.AddChild(_rootBox);

        // =========================================================================
        // 1. PERSISTENT COMPACT STRIP
        // =========================================================================
        _stripWrap = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        _stripWrap.AddThemeConstantOverride("separation", (int)(5 * _scale));
        _rootBox.AddChild(_stripWrap);

        // ---- 1a. Draggable Control Header ----
        _headerBar = new PanelContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Stop,
        };
        StyleBoxFlat hdrBox = new StyleBoxFlat
        {
            BgColor = new Color(0.102f, 0.094f, 0.082f, 0.96f),
            BorderColor = SubtleBorder,
            BorderWidthBottom = 1,
        };
        hdrBox.SetCornerRadiusAll((int)(6 * _scale));
        hdrBox.ContentMarginLeft = hdrBox.ContentMarginRight = 7f * _scale;
        hdrBox.ContentMarginTop = hdrBox.ContentMarginBottom = 4f * _scale;
        _padRegs.Add(new PadReg(hdrBox, 7f, 4f, 6));
        _headerBar.AddThemeStyleboxOverride("panel", hdrBox);
        _headerBar.GuiInput += OnHeaderGuiInput;
        _stripWrap.AddChild(_headerBar);

        HBoxContainer hdrRow = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        hdrRow.AddThemeConstantOverride("separation", (int)(4 * _scale));
        _headerBar.AddChild(hdrRow);

        _titleLbl = new Label
        {
            Text = $"Lens {Entry.Version}",
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        RegFont(_titleLbl, TitleFs, bold: true);
        _titleLbl.AddThemeColorOverride("font_color", Gold);
        hdrRow.AddChild(_titleLbl);

        _statusLbl = new Label
        {
            Text = T("启动中", "Init"),
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            ClipText = true,
            TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        RegFont(_statusLbl, SubFs, bold: false);
        _statusLbl.AddThemeColorOverride("font_color", Muted);
        hdrRow.AddChild(_statusLbl);

        _highlightBtn = MakeHeaderButton(
            _highlightsOn ? T("高亮开", "HL On") : T("高亮关", "HL Off"),
            T($"开关画面悬浮高亮 ({cfg.ToggleHighlightKey})", $"Toggle in-world overlays ({cfg.ToggleHighlightKey})"),
            _highlightsOn ? Gold : Muted
        );
        _highlightBtn.Visible = cfg.EnableInWorldOverlays;
        _highlightBtn.Pressed += () => HighlightToggled?.Invoke();
        hdrRow.AddChild(_highlightBtn);

        _minimalBtn = MakeHeaderButton(
            T("极简", "Mini"),
            T("切换超级极简 / 标准紧凑面板", "Switch Super-Minimal / Standard HUD"),
            Gold
        );
        _minimalBtn.Pressed += ToggleMinimalMode;
        hdrRow.AddChild(_minimalBtn);

        _scaleBtn = MakeHeaderButton(
            BuildScaleLabel(),
            T("循环字体与面板缩放（自动保存）", "Cycle HUD & overlay font size (auto-saved)"),
            Cream
        );
        _scaleBtn.Pressed += CycleScale;
        hdrRow.AddChild(_scaleBtn);

        _langBtn = MakeHeaderButton(Labels.Chinese ? "中" : "EN", T("切换中文 / English", "Switch Chinese / English"), Gold);
        _langBtn.Pressed += () => LanguageToggled?.Invoke();
        hdrRow.AddChild(_langBtn);

        _expandBtn = MakeExpandToggleButton(out _expandBtnNorm, out _expandBtnHover);
        _expandBtn.Pressed += ToggleExpand;
        hdrRow.AddChild(_expandBtn);

        // ---- 1a-min. Super-Minimal Strip Host ----
        _minimalWrap = new VBoxContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            Visible = false,
        };
        _minimalWrap.AddThemeConstantOverride("separation", (int)(3 * _scale));
        _stripWrap.AddChild(_minimalWrap);

        // ---- 1b. Full-Width Primary Focus Pill ----
        _corePrimaryBtn = MakeCorePillButton(
            T("等待进入单人标准对局...", "Waiting for a singleplayer standard run..."),
            Gold,
            align: HorizontalAlignment.Left,
            baseFs: CoreFs,
            out _corePrimaryStyle
        );
        _corePrimaryBtn.Pressed += ToggleExpand;
        _stripWrap.AddChild(_corePrimaryBtn);

        // ---- 1c. Compact Dynamic Visual Cards ----
        _decision = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, Visible = false };
        _decision.AddThemeConstantOverride("separation", (int)(5 * _scale));
        _stripWrap.AddChild(_decision);

        _alertHost = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, Visible = false };
        _alertHost.AddThemeConstantOverride("separation", 4);
        _decision.AddChild(_alertHost);

        _combatHost = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, Visible = false };
        _combatHost.AddThemeConstantOverride("separation", 4);
        _decision.AddChild(_combatHost);

        _offersHost = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, Visible = false };
        _offersHost.AddThemeConstantOverride("separation", 4);
        _decision.AddChild(_offersHost);

        _insightHost = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, Visible = false };
        _insightHost.AddThemeConstantOverride("separation", 4);
        _decision.AddChild(_insightHost);

        _flipHost = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, Visible = false };
        _flipHost.AddThemeConstantOverride("separation", 4);
        _decision.AddChild(_flipHost);

        // ---- 1c-5d. Compact 5D Deck Radar Card (right above Elite/Boss threat cards) ----
        _deckRadarHost = new VBoxContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            Visible = false,
        };
        _deckRadarHost.AddThemeConstantOverride("separation", 4);
        _stripWrap.AddChild(_deckRadarHost);

        // ---- 1d. Structured 2-Column Threat & Boss Mini-Cards ----
        _threatMiniRow = new HBoxContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            Visible = false,
        };
        _threatMiniRow.AddThemeConstantOverride("separation", (int)(5 * _scale));
        _stripWrap.AddChild(_threatMiniRow);

        // ---- 1e. Live Wishlist Hit Banner ----
        BuildWishHitBanner();

        // =========================================================================
        // 2. EXPANDED VISUAL TABBED DASHBOARD (Scrollable, zero ant-font shrink!)
        // =========================================================================
        _detailWrap = new VBoxContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            Visible = false,
        };
        _detailWrap.AddThemeConstantOverride("separation", (int)(5 * _scale));
        _rootBox.AddChild(_detailWrap);

        _tabBar = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        _tabBar.AddThemeConstantOverride("separation", (int)(4 * _scale));
        _detailWrap.AddChild(_tabBar);

        for (int i = 0; i < 4; i++)
        {
            int tabIdx = i;
            _tabBtns[i] = MakeTabPillButton("", out _tabBtnStyles[i]);
            _tabBtns[i].Pressed += () => SelectTab(tabIdx, userInitiated: true);
            _tabBar.AddChild(_tabBtns[i]);
        }

        _detailScroll = new ScrollContainer
        {
            HorizontalScrollMode = ScrollContainer.ScrollMode.Disabled,
            VerticalScrollMode = ScrollContainer.ScrollMode.Auto,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            SizeFlagsVertical = Control.SizeFlags.ExpandFill,
            FollowFocus = false,
        };
        StyleScrollContainer(_detailScroll);
        _detailWrap.AddChild(_detailScroll);

        MarginContainer scrollPad = new MarginContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        scrollPad.AddThemeConstantOverride("margin_right", 3);
        scrollPad.AddThemeConstantOverride("margin_top", 2);
        scrollPad.AddThemeConstantOverride("margin_bottom", 2);
        _detailScroll.AddChild(scrollPad);

        _detailInner = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        _detailInner.AddThemeConstantOverride("separation", (int)(6 * _scale));
        scrollPad.AddChild(_detailInner);

        _detailFooter = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        _detailFooter.AddThemeConstantOverride("separation", (int)(5 * _scale));
        _detailWrap.AddChild(_detailFooter);

        _wishQuickBtn = MakeHeaderButton("", "", Gold);
        _wishQuickBtn.Visible = _cfg.WishView != 2;
        _wishQuickBtn.Pressed += ToggleWishes;
        _detailFooter.AddChild(_wishQuickBtn);

        _exportBtn = MakeHeaderButton("", "", Muted);
        _exportBtn.Pressed += () => ExportCaseRequested?.Invoke();
        _detailFooter.AddChild(_exportBtn);

        _footerMetaLbl = new Label
        {
            Text = "",
            HorizontalAlignment = HorizontalAlignment.Right,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            ClipText = true,
            TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        RegFont(_footerMetaLbl, MicroFs, bold: false);
        _footerMetaLbl.AddThemeColorOverride("font_color", Muted);
        _detailFooter.AddChild(_footerMetaLbl);

        ApplyLanguage();
        SetIdle(T("等待单人标准 A10 对局", "Waiting for standard single-player A10"));
    }

    public void SetStatus(string status) => _statusLbl.Text = status;

    public void SetIdle(string message, bool pending = false)
    {
        if (_isIdle && _idleMessage == message && _idlePending == pending
            && ((IsMinimalActive && _minimalWrap.Visible) || (!IsMinimalActive && _corePrimaryBtn.Visible)))
            return;
        _isIdle = true;
        _idleMessage = message;
        _idlePending = pending;
        _combatOverlaySuppressed = false;
        _lastReply = null;
        _lastLocalLabels = null;
        _hasCounterfactuals = false;
        _previewKey = null;
        _choicePin = null;
        _hoveredRewardAction = null;
        _hudHoverAction = null;
        _radar5dTargetId = null;
        _radar5dGameId = null;
        _userPickedTab = false;
        RenderIdleState();
    }

    private void RenderIdleState()
    {
        UpdateHeaderChromeVisuals();
        ClearChildren(_minimalWrap);
        ClearChildren(_alertHost);
        ClearChildren(_combatHost);
        ClearChildren(_offersHost);
        ClearChildren(_insightHost);
        ClearChildren(_flipHost);
        ClearChildren(_deckRadarHost);
        ClearChildren(_threatMiniRow);
        _alertHost.Visible = false;
        _combatHost.Visible = false;
        _offersHost.Visible = false;
        _insightHost.Visible = false;
        _flipHost.Visible = false;
        _decision.Visible = false;
        _deckRadarHost.Visible = false;
        _threatMiniRow.Visible = false;
        _detailWrap.Visible = false;
        ClearWishesView();
        ClearWhiteboxStripBadges();
        if (IsMinimalActive)
        {
            _corePrimaryBtn.Visible = false;
            RenderMinimalIdleCard(_idleMessage, _idlePending);
        }
        else
        {
            _minimalWrap.Visible = false;
            _corePrimaryBtn.Visible = true;
            _corePrimaryBtn.Text = _corePrimaryBtn.TooltipText = _idleMessage;
            _corePrimaryBtn.AddThemeColorOverride("font_color", _idlePending ? Cyan : Muted);
            _corePrimaryStyle.BorderColor = GoldDim;
        }
        FitPanelSize();
    }

    public void SetPreviewKey(string? key)
    {
        if (string.Equals(_previewKey, key, StringComparison.Ordinal)) return;
        _previewKey = key;
        if (_lastReply != null && !_isIdle) ScheduleRender();
    }

    public void SetHoveredRewardAction(int? actionIdx)
    {
        if (_hoveredRewardAction == actionIdx) return;
        _hoveredRewardAction = actionIdx;
        if (_lastReply != null && !_isIdle && LastScreenKind == "CARD_REWARD") ScheduleRender();
    }

    public void RenderReply(JsonObject resp, IReadOnlyList<string>? localActionLabels)
    {
        if (resp["op"] != null) return;
        if (!OptBool(resp["ok"]))
        {
            string errTxt = Field(resp, "error");
            SetIdle(errTxt.Length > 0 ? errTxt : T("分析不可用", "Analysis unavailable"), pending: true);
            _statusLbl.Text = T("未分析", "Unavailable");
            return;
        }
        bool isNewFrame = resp["id"]?.ToJsonString() != _lastReply?["id"]?.ToJsonString()
            || resp["game"]?.ToJsonString() != _lastReply?["game"]?.ToJsonString()
            || Field(resp["binding"], "frame_fingerprint") != Field(_lastReply?["binding"], "frame_fingerprint");
        bool screenChanged = !string.Equals(
            Field(resp, "screen_kind"),
            Field(_lastReply, "screen_kind"),
            StringComparison.Ordinal);
        if (isNewFrame)
        {
            _choicePin = null;
            _previewKey = null;
            _hoveredRewardAction = null;
            _hudHoverAction = null;
            _combatOverlaySuppressed = false;
        }
        if (screenChanged)
        {
            _userPickedTab = false;
            _combatOverlaySuppressed = false;
        }
        _isIdle = false;
        _lastReply = resp;
        _lastLocalLabels = localActionLabels;
        _hasCounterfactuals = resp["rationale"]?["counterfactuals"] is JsonArray cfs && cfs.Count > 0;
        if (!_hasCounterfactuals) _previewKey = null;
        if (!_userPickedTab)
        {
            _activeTab = DefaultTabForScreen(Field(resp, "screen_kind"));
        }
        RenderCurrentReply();
    }

    private static int DefaultTabForScreen(string screen) => screen switch
    {
        "COMBAT" => TabRadar,
        _ => TabDecision,
    };

    // Never destroy/rebuild Godot child controls synchronously inside their own GuiInput / MouseEntered /
    // MouseExited / Pressed callbacks: RemoveChild() synchronously emits MouseExited while the parent is locked.
    private void ScheduleRender()
    {
        if (_disposed || _renderScheduled) return;
        _renderScheduled = true;
        Callable.From(() =>
        {
            _renderScheduled = false;
            if (!_disposed && !_isIdle && _lastReply != null) RenderCurrentReply();
        }).CallDeferred();
    }

    private void RenderCurrentReply()
    {
        if (_disposed || _lastReply is not JsonObject resp || _isIdle) return;
        if (_isRendering)
        {
            ScheduleRender();
            return;
        }
        _isRendering = true;
        try
        {
            bool mismatch = !string.IsNullOrEmpty(_serverVersion) && _serverVersion != Entry.Version;
            if (mismatch)
            {
                _statusLbl.Text = T("版本不符", "Mismatch");
                _statusLbl.AddThemeColorOverride("font_color", Bad);
            }
            else if (LastScreenKind == "CARD_REWARD" && resp["rationale"]?["advisor_view"] is JsonObject av)
            {
                bool conflict = OptBool(av["conflict"]);
                string align = Field(av, "alignment");
                string alignLbl = Field(av, "alignment_label");
                if (conflict)
                {
                    _statusLbl.Text = T("选牌 · 首选冲突", "Reward · Conflict");
                    _statusLbl.AddThemeColorOverride("font_color", Bad);
                }
                else if (!string.IsNullOrEmpty(alignLbl))
                {
                    _statusLbl.Text = $"{ScreenDisplayName("CARD_REWARD")} · {alignLbl}";
                    Color badgeCol = align == "aligned" ? Gold : align == "same_weights_recompute" ? Cyan : Muted;
                    _statusLbl.AddThemeColorOverride("font_color", badgeCol);
                }
                else
                {
                    _statusLbl.Text = ScreenDisplayName("CARD_REWARD");
                    _statusLbl.AddThemeColorOverride("font_color", Muted);
                }
            }
            else
            {
                _statusLbl.Text = ScreenDisplayName(LastScreenKind ?? "");
                _statusLbl.AddThemeColorOverride("font_color", Muted);
            }
            _statusLbl.TooltipText = $"SpireLens {Entry.Version} · Server {_serverVersion ?? "?"}";
            UpdateHeaderChromeVisuals();
            JsonObject? preview = FindActivePreview(resp, _previewKey);
            if (IsMinimalActive)
            {
                ClearChildren(_alertHost);
                ClearChildren(_combatHost);
                ClearChildren(_offersHost);
                ClearChildren(_insightHost);
                ClearChildren(_flipHost);
                ClearChildren(_deckRadarHost);
                ClearChildren(_threatMiniRow);
                _alertHost.Visible = false;
                _combatHost.Visible = false;
                _offersHost.Visible = false;
                _insightHost.Visible = false;
                _flipHost.Visible = false;
                _decision.Visible = false;
                _deckRadarHost.Visible = false;
                _threatMiniRow.Visible = false;
                _corePrimaryBtn.Visible = false;
                _detailWrap.Visible = false;
                ClearWishesView();
                ClearWhiteboxStripBadges();
                RenderMinimalStrip(resp, preview);
            }
            else
            {
                ClearChildren(_minimalWrap);
                _minimalWrap.Visible = false;
                RenderDecision(resp, preview);
                RenderWhiteboxCompactGuardrails(resp);
                RenderWhiteboxStripSaeBadges(resp);
                RenderWishHitBanner(resp);
                _detailWrap.Visible = _expanded;
                if (_expanded)
                {
                    UpdateTabBarVisuals();
                    RenderExpandedDashboard(resp, preview);
                }
            }
            FitPanelSize();
        }
        catch (Exception ex)
        {
            Log.Warn($"HUD render failed: {ex.Message}");
        }
        finally
        {
            _isRendering = false;
        }
    }

    private static JsonObject? FindActivePreview(JsonObject resp, string? key)
    {
        if (string.IsNullOrEmpty(key)) return null;
        if (resp["rationale"]?["counterfactuals"] is not JsonArray cfs) return null;
        foreach (JsonNode? node in cfs)
        {
            if (node is JsonObject cf && string.Equals(Field(cf, "key"), key, StringComparison.Ordinal))
                return cf;
        }
        return null;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            if (GodotObject.IsInstanceValid(_layer)) _layer.QueueFree();
        }
        catch { }
    }
}
