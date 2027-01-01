using System.Reflection;
using System.Text.RegularExpressions;
using Xunit;

namespace Supprocom.CSharp2CUDA.Functions.Tests;

public sealed partial class ResearchDisclosureTests
{
    private const BindingFlags Declared =
        BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;

    [Fact]
    public void EveryPublicNameStandsInARowAndNothingIsInWork()
    {
        var lines = File.ReadAllLines(Path.Combine(Repository.Root, "RESEARCH-DISCLOSURE.md"));

        // The names in backticks in the function column.
        var rows = lines
            .Where(line => line.StartsWith('|'))
            .Select(line => line.Split('|')[1])
            .SelectMany(cell => Quoted().Matches(cell).Select(match => match.Groups["name"].Value))
            .ToHashSet(StringComparer.Ordinal);
        var names = PublicNames().ToHashSet(StringComparer.Ordinal);

        Assert.NotEmpty(names);
        Assert.Empty(names.Where(name => !rows.Contains(name)).Order(StringComparer.Ordinal));
        Assert.DoesNotContain(lines, line => line.Contains("in work", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void EveryRowHasThreeCells()
    {
        // A name, a result and a source; a bar inside a cell is written \|.
        var rows = File.ReadAllLines(Path.Combine(Repository.Root, "RESEARCH-DISCLOSURE.md"))
            .Where(line => line.StartsWith('|'))
            .ToArray();

        Assert.NotEmpty(rows);
        Assert.Empty(rows.Where(row => row.Replace("\\|", "", StringComparison.Ordinal).Count(c => c == '|') != 4));
    }

    // The names on types and their members. A static class's name is a compiler option, not a function,
    // so only its members count.
    private static IEnumerable<string> PublicNames() =>
        typeof(CudaCalls).Assembly.GetExportedTypes()
            .SelectMany(type => type.GetMembers(Declared)
                .Concat(type is { IsAbstract: true, IsSealed: true } ? [] : [(MemberInfo)type]))
            .Select(member => member.GetCustomAttribute<CudaNameAttribute>(inherit: false)?.Name)
            .OfType<string>();

    [GeneratedRegex("`(?<name>[^`]+)`", RegexOptions.ExplicitCapture, 1000)]
    private static partial Regex Quoted();
}
