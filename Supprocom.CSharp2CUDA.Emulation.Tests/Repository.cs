namespace Supprocom.CSharp2CUDA.Emulation.Tests;

/// <summary>The files of the repository that the tests run from.</summary>
internal static class Repository
{
    /// <summary>Gets the folder that holds the solution, above the folder of the test assembly.</summary>
    internal static string Root
    {
        get
        {
            var folder = new DirectoryInfo(AppContext.BaseDirectory);
            while (!File.Exists(Path.Combine(folder.FullName, "Supprocom.CSharp2CUDA.Emulation.slnx")))
            {
                folder = folder.Parent ?? throw new DirectoryNotFoundException("No solution above the tests.");
            }

            return folder.FullName;
        }
    }
}
