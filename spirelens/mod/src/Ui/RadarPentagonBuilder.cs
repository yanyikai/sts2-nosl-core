using System;
using Godot;

namespace SpireLens.Ui;

/// <summary>
/// Pure native Godot 4 scene-tree 5D pentagon renderer using standard Control + Polygon2D + Line2D + Label.
/// Uses zero custom Control subclassing or Godot C# source-generator overrides so it renders reliably
/// inside any plain .NET 9 Harmony mod assembly.
/// </summary>
internal static class RadarPentagonBuilder
{
    internal sealed class Spec
    {
        public float Width;
        public float Height;
        public float Scale = 1.0f;
        public int[] DeckScores = new int[5];
        public int[]? TargetThresholds;
        public int[]? PreviewScores;
        public string[] Labels = new string[5];
        public Color DeckAccent;
        public bool Compact = true;
    }

    private static readonly Color GridRingCol = new Color(0.808f, 0.714f, 0.541f, 0.14f);
    private static readonly Color GridOuterCol = new Color(0.800f, 0.659f, 0.424f, 0.30f);
    private static readonly Color AxisCol = new Color(0.808f, 0.714f, 0.541f, 0.16f);
    private static readonly Color RedFillCol = new Color(0.769f, 0.357f, 0.314f, 0.12f);
    private static readonly Color RedStrokeCol = new Color(0.769f, 0.357f, 0.314f, 0.80f);
    private static readonly Color CyanFillCol = new Color(0.494f, 0.592f, 0.671f, 0.18f);
    private static readonly Color CyanStrokeCol = new Color(0.494f, 0.592f, 0.671f, 0.92f);
    private static readonly Color CreamCol = new Color(0.925f, 0.902f, 0.855f, 0.92f);
    private static readonly Color GoodCol = new Color(0.424f, 0.639f, 0.471f, 0.94f);
    private static readonly Color BadCol = new Color(0.769f, 0.357f, 0.314f, 0.94f);
    private static readonly Color MidCol = new Color(0.776f, 0.647f, 0.361f, 0.94f);

    public static Control Build(Spec spec)
    {
        float sc = Math.Clamp(spec.Scale, 0.80f, 1.60f);
        float w = spec.Width * sc;
        float h = spec.Height * sc;
        Vector2 center = new Vector2(w * 0.50f, h * (spec.Compact ? 0.525f : 0.515f));
        float radius = (spec.Compact ? MathF.Min(w, h) * 0.315f : MathF.Min(w, h) * 0.325f);

        Control root = new Control
        {
            CustomMinimumSize = new Vector2(w, h),
            SizeFlagsHorizontal = spec.Compact ? Control.SizeFlags.ShrinkBegin : Control.SizeFlags.ShrinkCenter,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            ClipContents = false,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };

        // 1. Concentric grid pentagons (25 / 50 / 75 / 100)
        for (int ring = 1; ring <= 4; ring++)
        {
            float frac = ring * 0.25f;
            Vector2[] rPts = ComputePentagon(center, radius * frac);
            AddClosedLine(
                root,
                rPts,
                ring == 4 ? GridOuterCol : GridRingCol,
                (ring == 4 ? 1.25f : 0.9f) * sc);
        }

        // 2. Five radial spokes from center to outer vertices
        Vector2[] outerPts = ComputePentagon(center, radius);
        for (int i = 0; i < 5; i++)
        {
            AddSegment(root, center, outerPts[i], AxisCol, 0.9f * sc);
        }

        // 3. Layer 2 (Bottom data layer): Restrained terracotta dashed monster threshold polygon
        if (spec.TargetThresholds != null && spec.TargetThresholds.Length == 5)
        {
            Vector2[] thrPts = ComputeScorePentagon(center, radius, spec.TargetThresholds);
            AddFilledPolygon(root, thrPts, RedFillCol);
            AddDashedClosedLine(
                root,
                thrPts,
                RedStrokeCol,
                (spec.Compact ? 1.5f : 1.8f) * sc,
                dashLen: (spec.Compact ? 4.0f : 5.2f) * sc,
                gapLen: (spec.Compact ? 2.6f : 3.2f) * sc);
        }

        // 4. Layer 1 (Primary): Character-accent deck polygon
        Vector2[] deckPts = ComputeScorePentagon(center, radius, spec.DeckScores);
        Color deckFill = new Color(spec.DeckAccent.R, spec.DeckAccent.G, spec.DeckAccent.B, 0.28f);
        Color deckStroke = new Color(spec.DeckAccent.R, spec.DeckAccent.G, spec.DeckAccent.B, 0.96f);
        AddFilledPolygon(root, deckPts, deckFill);
        AddClosedLine(root, deckPts, deckStroke, (spec.Compact ? 2.0f : 2.4f) * sc);

        // 5. Layer 3 (Optional Hover Preview): Cyan translucent fill + dashed outline
        Vector2[]? prevPts = null;
        if (spec.PreviewScores != null && spec.PreviewScores.Length == 5)
        {
            prevPts = ComputeScorePentagon(center, radius, spec.PreviewScores);
            AddFilledPolygon(root, prevPts, CyanFillCol);
            AddDashedClosedLine(
                root,
                prevPts,
                CyanStrokeCol,
                (spec.Compact ? 1.9f : 2.3f) * sc,
                dashLen: (spec.Compact ? 4.5f : 6.0f) * sc,
                gapLen: (spec.Compact ? 3.0f : 3.8f) * sc);
        }

        // 6. Vertex dots on deck polygon (red if deficit > 4 vs target, else character accent)
        float dotR = (spec.Compact ? 2.8f : 3.6f) * sc;
        for (int i = 0; i < 5; i++)
        {
            int sv = spec.DeckScores[i];
            int rv = (spec.TargetThresholds != null && spec.TargetThresholds.Length == 5)
                ? spec.TargetThresholds[i]
                : 0;
            bool deficit = rv > 0 && (rv - sv) > 4;
            Color dotCol = deficit ? BadCol : deckStroke;
            AddDot(root, deckPts[i], dotR, dotCol);

            if (prevPts != null && spec.PreviewScores != null && spec.PreviewScores[i] != sv)
            {
                AddDot(root, prevPts[i], dotR * 0.85f, CyanStrokeCol);
            }
        }

        // 7. Crisp vertex labels positioned cleanly around the pentagon
        int labelFs = Math.Max(10, (int)Math.Round((spec.Compact ? 11 : 12) * sc));
        Font? font = LensHud.BoldFont ?? LensHud.BodyFont;
        for (int i = 0; i < 5; i++)
        {
            float angle = VertexAngle(i);
            float cos = MathF.Cos(angle);
            float sin = MathF.Sin(angle);

            int sv = spec.DeckScores[i];
            int rv = (spec.TargetThresholds != null && spec.TargetThresholds.Length == 5)
                ? spec.TargetThresholds[i]
                : 0;
            int? pv = (spec.PreviewScores != null && spec.PreviewScores.Length == 5)
                ? spec.PreviewScores[i]
                : null;

            string title = (spec.Labels != null && i < spec.Labels.Length && !string.IsNullOrEmpty(spec.Labels[i]))
                ? spec.Labels[i]
                : $"D{i + 1}";

            string txt;
            Color txtCol = CreamCol;
            if (spec.Compact)
            {
                txt = title;
                if (pv.HasValue && pv.Value != sv)
                    txtCol = pv.Value > sv ? CyanStrokeCol : MidCol;
                else if (rv > 0 && rv - sv > 4)
                    txtCol = BadCol;
                else if (rv > 0 && sv >= rv)
                    txtCol = GoodCol;
            }
            else
            {
                if (pv.HasValue && pv.Value != sv)
                {
                    int delta = pv.Value - sv;
                    txt = $"{title}\n{sv}→{pv.Value} ({delta:+0;-0})";
                    txtCol = delta > 0 ? CyanStrokeCol : BadCol;
                }
                else if (rv > 0)
                {
                    txt = $"{title}\n{sv}/{rv}";
                    txtCol = (rv - sv > 4) ? BadCol : (sv >= rv ? GoodCol : MidCol);
                }
                else
                {
                    txt = $"{title}\n{sv}";
                }
            }

            float boxW = (spec.Compact ? 42f : 80f) * sc;
            float boxH = (spec.Compact ? 16f : 30f) * sc;
            float padR = spec.Compact
                ? (i == 0 ? 12.5f : (i == 1 || i == 4 ? 17.0f : 15.0f)) * sc
                : (i == 0 ? 22.0f : (i == 1 || i == 4 ? 32.0f : 26.0f)) * sc;

            Vector2 anchor = center + new Vector2(cos * (radius + padR), sin * (radius + padR));
            // Fine-tune side vertex horizontal offset so labels never clip at left/right bounds
            if (i == 1) anchor.X += (spec.Compact ? 3f : 8f) * sc;
            else if (i == 4) anchor.X -= (spec.Compact ? 3f : 8f) * sc;
            else if (i == 0) anchor.Y -= (spec.Compact ? 2f : 4f) * sc;

            float lx = Math.Clamp(anchor.X - boxW * 0.5f, 0f, Math.Max(0f, w - boxW));
            float ly = Math.Clamp(anchor.Y - boxH * 0.5f, 0f, Math.Max(0f, h - boxH));

            Label lbl = new Label
            {
                Text = txt,
                Position = new Vector2(lx, ly),
                Size = new Vector2(boxW, boxH),
                HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Center,
                AutowrapMode = TextServer.AutowrapMode.Off,
                ClipText = false,
                MouseFilter = Control.MouseFilterEnum.Ignore,
            };
            if (font != null) lbl.AddThemeFontOverride("font", font);
            lbl.AddThemeFontSizeOverride("font_size", labelFs);
            lbl.AddThemeColorOverride("font_color", txtCol);
            root.AddChild(lbl);
        }

        return root;
    }

    private static float VertexAngle(int i) => -MathF.PI * 0.5f + i * (2f * MathF.PI / 5f);

    private static Vector2[] ComputePentagon(Vector2 center, float r)
    {
        Vector2[] pts = new Vector2[5];
        for (int i = 0; i < 5; i++)
        {
            float a = VertexAngle(i);
            pts[i] = center + new Vector2(MathF.Cos(a) * r, MathF.Sin(a) * r);
        }
        return pts;
    }

    private static Vector2[] ComputeScorePentagon(Vector2 center, float maxRadius, int[] scores)
    {
        Vector2[] pts = new Vector2[5];
        for (int i = 0; i < 5; i++)
        {
            float frac = Math.Clamp(scores[i] / 100f, 0.04f, 1.0f);
            float a = VertexAngle(i);
            pts[i] = center + new Vector2(MathF.Cos(a) * maxRadius * frac, MathF.Sin(a) * maxRadius * frac);
        }
        return pts;
    }

    private static void AddFilledPolygon(Control parent, Vector2[] pts, Color color)
    {
        Polygon2D poly = new Polygon2D
        {
            Polygon = pts,
            Color = color,
        };
        parent.AddChild(poly);
    }

    private static void AddClosedLine(Control parent, Vector2[] pts, Color color, float width)
    {
        Vector2[] closed = new Vector2[pts.Length + 1];
        Array.Copy(pts, closed, pts.Length);
        closed[pts.Length] = pts[0];
        Line2D line = new Line2D
        {
            Points = closed,
            Width = width,
            DefaultColor = color,
            Antialiased = true,
            JointMode = Line2D.LineJointMode.Round,
        };
        parent.AddChild(line);
    }

    private static void AddSegment(Control parent, Vector2 a, Vector2 b, Color color, float width)
    {
        Line2D line = new Line2D
        {
            Points = new[] { a, b },
            Width = width,
            DefaultColor = color,
            Antialiased = true,
        };
        parent.AddChild(line);
    }

    private static void AddDashedClosedLine(
        Control parent,
        Vector2[] pts,
        Color color,
        float width,
        float dashLen,
        float gapLen)
    {
        float step = MathF.Max(2f, dashLen + gapLen);
        for (int i = 0; i < pts.Length; i++)
        {
            Vector2 a = pts[i];
            Vector2 b = pts[(i + 1) % pts.Length];
            Vector2 diff = b - a;
            float dist = diff.Length();
            if (dist < 1f) continue;
            Vector2 dir = diff / dist;
            for (float d = 0f; d < dist; d += step)
            {
                float dEnd = MathF.Min(dist, d + dashLen);
                if (dEnd - d < 0.8f) break;
                AddSegment(parent, a + dir * d, a + dir * dEnd, color, width);
            }
        }
    }

    private static void AddDot(Control parent, Vector2 center, float r, Color color)
    {
        const int segs = 8;
        Vector2[] pts = new Vector2[segs];
        for (int i = 0; i < segs; i++)
        {
            float a = i * (2f * MathF.PI / segs);
            pts[i] = center + new Vector2(MathF.Cos(a) * r, MathF.Sin(a) * r);
        }
        AddFilledPolygon(parent, pts, color);
    }
}
