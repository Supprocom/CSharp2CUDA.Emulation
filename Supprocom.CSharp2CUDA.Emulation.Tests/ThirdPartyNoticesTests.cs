using System.Text.RegularExpressions;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

public sealed partial class ThirdPartyNoticesTests
{
    private const string FileMark = "C#: ";

    [Fact]
    public void TheNoticesAndThePortedFilesNameEachOtherWithTheSameCopyrightLines()
    {
        var library = Path.Combine(Repository.Root, "Supprocom.CSharp2CUDA.Emulation");

        // An entry is a block of lines: the path of the ported file, the C# files, then its copyright lines.
        var entries = File.ReadAllText(Path.Combine(Repository.Root, "THIRD-PARTY-NOTICES.txt"))
            .Split("\n\n")
            .Select(block => block.TrimEnd('\n').Split('\n'))
            .Where(lines => lines[0].StartsWith("src/", StringComparison.Ordinal))
            .ToDictionary(lines => lines[0], StringComparer.Ordinal);
        var named = new List<string>();
        var differing = new List<string>();
        foreach (var path in Directory.EnumerateFiles(library, "*.cs", SearchOption.AllDirectories))
        {
            var file = Path.GetRelativePath(library, path).Replace('\\', '/');
            var text = File.ReadAllText(path);
            var paragraphs = text.Split("\n\n").Select(paragraph => paragraph.Trim('\n')).ToHashSet(StringComparer.Ordinal);
            foreach (var source in PortedFrom().Matches(text).Select(match => match.Groups["path"].Value))
            {
                named.Add($"{source} {FileMark}{file}");
                if (entries.TryGetValue(source, out var entry)
                    && !paragraphs.Contains(string.Join('\n', entry.Skip(1).Where(line => !IsFileLine(line)))))
                {
                    differing.Add($"{file}: {source}");
                }
            }
        }

        var listed = entries.SelectMany(entry => entry.Value.Skip(1)
            .Where(IsFileLine)
            .DefaultIfEmpty("no C# file")
            .Select(line => $"{entry.Key} {line}"));

        Assert.NotEmpty(named);
        Assert.Equal(listed.Order(StringComparer.Ordinal), named.Order(StringComparer.Ordinal));
        Assert.Empty(differing);
    }

    private static bool IsFileLine(string line) => line.StartsWith(FileMark, StringComparison.Ordinal);

    [GeneratedRegex(@"ported to C# from (?<path>\S+)", RegexOptions.IgnoreCase | RegexOptions.ExplicitCapture, 1000)]
    private static partial Regex PortedFrom();
}
