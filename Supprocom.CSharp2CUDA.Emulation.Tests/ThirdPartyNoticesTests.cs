using System.Text.RegularExpressions;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

public sealed partial class ThirdPartyNoticesTests
{
    [Fact]
    public void EveryPortedFileStandsInTheNoticesWithItsCopyrightLines()
    {
        var library = Path.Combine(Repository.Root, "Supprocom.CSharp2CUDA.Emulation");

        // An entry is a block of lines that starts with the path of the ported file.
        var entries = File.ReadAllText(Path.Combine(Repository.Root, "THIRD-PARTY-NOTICES.txt"))
            .Split("\n\n")
            .Select(block => block.Split('\n'))
            .ToDictionary(lines => lines[0], StringComparer.Ordinal);
        var missing = new List<string>();
        var ported = 0;
        foreach (var path in Directory.EnumerateFiles(library, "*.cs", SearchOption.AllDirectories))
        {
            var file = Path.GetRelativePath(library, path).Replace('\\', '/');
            var text = File.ReadAllText(path);
            foreach (var source in PortedFrom().Matches(text).Select(match => match.Groups["path"].Value))
            {
                ported++;
                var copyright = CopyrightLines(text);
                if (copyright.Length == 0
                    || !entries.TryGetValue(source, out var entry)
                    || !entry.Contains("C#: " + file, StringComparer.Ordinal)
                    || !string.Join('\n', entry).Contains(string.Join('\n', copyright), StringComparison.Ordinal))
                {
                    missing.Add($"{file}: {source}");
                }
            }
        }

        Assert.NotEqual(0, ported);
        Assert.Empty(missing);
    }

    // The header's lines from the first copyright line to the next blank line, without comment marks.
    private static string[] CopyrightLines(string text) =>
        text.Split('\n')
            .Select(line => line.Trim().TrimStart('/', '*').Trim())
            .SkipWhile(line => !line.StartsWith("Copyright (c)", StringComparison.OrdinalIgnoreCase))
            .TakeWhile(line => line.Length > 0)
            .ToArray();

    [GeneratedRegex(@"ported to C# from (?<path>\S+)", RegexOptions.IgnoreCase | RegexOptions.ExplicitCapture, 1000)]
    private static partial Regex PortedFrom();
}
