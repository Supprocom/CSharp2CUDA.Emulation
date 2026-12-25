using System.Reflection;
using System.Text.RegularExpressions;
using Xunit;

namespace Supprocom.CSharp2CUDA.Emulation.Tests;

public sealed partial class ResearchDisclosureTests
{
    private const BindingFlags Declared =
        BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;

    [Fact]
    public void EveryPublicNameStandsInAFinishedRow()
    {
        // The names in backticks in the function column, with whether a row that has them is still in work.
        var rows = File.ReadLines(Path.Combine(Repository.Root, "RESEARCH-DISCLOSURE.md"))
            .Where(line => line.StartsWith('|'))
            .Select(line => line.Split('|')[1])
            .SelectMany(cell => Quoted().Matches(cell)
                .Select(match => (Name: match.Groups["name"].Value, InWork: cell.Contains("(in work)", StringComparison.Ordinal))))
            .ToLookup(row => row.Name, row => row.InWork, StringComparer.Ordinal);
        var names = PublicNames().ToHashSet(StringComparer.Ordinal);

        Assert.NotEmpty(names);
        Assert.Empty(names.Where(name => !rows.Contains(name)).Order(StringComparer.Ordinal));
        Assert.Empty(names.Where(name => rows[name].Contains(value: true)).Order(StringComparer.Ordinal));
    }

    // The names on types and their members. A static class's name is a compiler option, not a function,
    // so only its members count.
    private static IEnumerable<string> PublicNames() =>
        typeof(Cuda).Assembly.GetExportedTypes()
            .SelectMany(type => type.GetMembers(Declared)
                .Concat(type is { IsAbstract: true, IsSealed: true } ? [] : [(MemberInfo)type]))
            .Select(member => member.GetCustomAttribute<CudaNameAttribute>(inherit: false)?.Name)
            .OfType<string>();

    [GeneratedRegex("`(?<name>[^`]+)`", RegexOptions.ExplicitCapture, 1000)]
    private static partial Regex Quoted();
}
